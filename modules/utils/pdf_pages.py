from __future__ import annotations

import errno
import hashlib
import math
import os
import shutil
import tempfile
import threading
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from io import BytesIO
from typing import Callable, Iterable

from PIL import Image, JpegImagePlugin

from .exceptions import OperationCancelledError


PDF_PAGE_PLAN_SCHEMA = 2
PdfMaterializationReceipt = tuple[str, int, int, str, str]
_PdfMaterializationSeal = tuple[str, int]
PDF_CACHE_LIMIT = 4
PDF_FILE_SIZE_LIMIT = 8 * 1024**3
PDF_PAGE_COUNT_LIMIT = 20_000
PDF_OBJECT_COUNT_LIMIT = 100_000
PDF_FORM_DEPTH_LIMIT = 15
PDF_RENDER_PIXEL_LIMIT = 100_000_000
PDF_RENDER_LONG_SIDE_LIMIT = 25_000
PDF_DECODE_BUFFER_LIMIT = 512 * 1024**2
PDF_RENDER_BASE_DPI = 600.0
PDF_GEOMETRY_RELATIVE_TOLERANCE = 1e-6

_RENDER_SEMAPHORE = threading.Semaphore(1)
_CACHE_LOCK = threading.RLock()
_CACHE_CONDITION = threading.Condition(_CACHE_LOCK)
_PDF_CACHE: "OrderedDict[tuple[int, str], _PdfCacheEntry]" = OrderedDict()
_CACHE_GENERATION = 0
_ACTIVE_SCANS = 0
_CACHE_CLOSING = False

_ERROR_CODES = {
    "PDF_PASSWORD_REQUIRED",
    "PDF_SOURCE_CHANGED",
    "PDF_PAGE_PLAN_FAILED",
    "PDF_PAGE_MATERIALIZATION_FAILED",
    "PDF_DISK_SPACE_INSUFFICIENT",
    "PDF_RESOURCE_LIMIT",
}


def normalize_pdf_import_format(value: object) -> str:
    return value if isinstance(value, str) and value in {"png", "jpeg"} else "png"
_DETAIL_CODES = {
    "password_required",
    "source_stat_changed",
    "source_hash_changed",
    "file_size_limit",
    "page_count_limit",
    "page_count_mismatch",
    "invalid_user_unit",
    "object_count_limit",
    "form_depth_limit",
    "page_scan_failed",
    "plan_schema_mismatch",
    "plan_source_mismatch",
    "page_index_invalid",
    "native_validation_failed",
    "lossless_validation_failed",
    "render_failed",
    "output_validation_failed",
    "disk_space_insufficient",
    "publish_failed",
}

_DISK_SPACE_ERRNOS = {errno.ENOSPC}
if hasattr(errno, "EDQUOT"):
    _DISK_SPACE_ERRNOS.add(errno.EDQUOT)
_DISK_SPACE_WINERRORS = {39, 112}


def _is_disk_space_error(error: BaseException) -> bool:
    current: BaseException | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if isinstance(current, OSError) and (
            current.errno in _DISK_SPACE_ERRNOS
            or getattr(current, "winerror", None) in _DISK_SPACE_WINERRORS
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _disk_space_import_error() -> "PdfImportError":
    return PdfImportError(
        "PDF_DISK_SPACE_INSUFFICIENT",
        retryable=True,
        detail_code="disk_space_insufficient",
    )


class PdfImportError(Exception):
    def __init__(
        self,
        code: str,
        *,
        page_index: int | None = None,
        retryable: bool = False,
        detail_code: str = "page_scan_failed",
    ) -> None:
        safe_code = code if code in _ERROR_CODES else "PDF_PAGE_PLAN_FAILED"
        safe_detail = detail_code if detail_code in _DETAIL_CODES else "page_scan_failed"
        self.code = safe_code
        self.page_index = page_index if isinstance(page_index, int) and page_index >= 0 else None
        self.retryable = bool(retryable)
        self.detail_code = safe_detail
        page = f" page={self.page_index + 1}" if self.page_index is not None else ""
        super().__init__(f"{self.code}{page} detail={self.detail_code}")


@dataclass(frozen=True)
class PdfSourceIdentity:
    size: int
    mtime_ns: int
    ctime_ns: int
    device_id: int
    file_id: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "PdfSourceIdentity":
        return cls(
            size=int(value.get("size", -1)),
            mtime_ns=int(value.get("mtime_ns", -1)),
            ctime_ns=int(value.get("ctime_ns", -1)),
            device_id=int(value.get("device_id", -1)),
            file_id=int(value.get("file_id", -1)),
            sha256=str(value.get("sha256", "")),
        )


@dataclass(frozen=True)
class PdfPagePlan:
    page_index: int
    strategy: str
    extension: str
    width: int
    height: int
    encoded_sha256: str | None
    canonical_pixel_sha256: str | None
    sample_sha256: str | None
    source_mode: str | None
    encoded_size: int | None
    requested_dpi: float
    applied_dpi: float
    requested_size: tuple[int, int]
    render_size: tuple[int, int]
    cap_applied: bool
    reason: str
    xobject_name: str | None
    source_identity: PdfSourceIdentity
    import_format: str = "png"
    schema_version: int = PDF_PAGE_PLAN_SCHEMA

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["source_identity"] = self.source_identity.to_dict()
        value["requested_size"] = list(self.requested_size)
        value["render_size"] = list(self.render_size)
        return value

    @classmethod
    def from_dict(cls, value: dict[str, object]) -> "PdfPagePlan":
        requested_size = value.get("requested_size", (0, 0))
        render_size = value.get("render_size", (0, 0))
        source_identity = value.get("source_identity", {})
        if not isinstance(source_identity, dict):
            source_identity = {}
        return cls(
            page_index=int(value.get("page_index", -1)),
            strategy=str(value.get("strategy", "render")),
            extension=str(value.get("extension", ".png")),
            width=int(value.get("width", 0)),
            height=int(value.get("height", 0)),
            encoded_sha256=_optional_text(value.get("encoded_sha256")),
            canonical_pixel_sha256=_optional_text(value.get("canonical_pixel_sha256")),
            sample_sha256=_optional_text(value.get("sample_sha256")),
            source_mode=_optional_text(value.get("source_mode")),
            encoded_size=_optional_int(value.get("encoded_size")),
            requested_dpi=float(value.get("requested_dpi", PDF_RENDER_BASE_DPI)),
            applied_dpi=float(value.get("applied_dpi", PDF_RENDER_BASE_DPI)),
            requested_size=_size_tuple(requested_size),
            render_size=_size_tuple(render_size),
            cap_applied=bool(value.get("cap_applied", False)),
            reason=str(value.get("reason", "render_required")),
            xobject_name=_optional_text(value.get("xobject_name")),
            source_identity=PdfSourceIdentity.from_dict(source_identity),
            import_format=normalize_pdf_import_format(value.get("import_format", "png")),
            schema_version=int(value.get("schema_version", -1)),
        )

    def warning_payload(self) -> dict[str, object] | None:
        if not self.cap_applied:
            return None
        return {
            "code": "PDF_RESOURCE_LIMIT",
            "page_number": self.page_index + 1,
            "requested_width": self.requested_size[0],
            "requested_height": self.requested_size[1],
            "applied_width": self.render_size[0],
            "applied_height": self.render_size[1],
        }


@dataclass
class _PdfCacheEntry:
    path: str
    identity: PdfSourceIdentity
    pike_pdf: object
    pdfium_pdf: object
    plans: dict[str, tuple[PdfPagePlan, ...]]
    lock: threading.RLock


def _optional_text(value: object) -> str | None:
    text = str(value or "")
    return text or None


def _optional_int(value: object) -> int | None:
    return None if value is None else int(value)


def _size_tuple(value: object) -> tuple[int, int]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return int(value[0]), int(value[1])
    return 0, 0


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _materialization_receipt(
    plan: PdfPagePlan,
    output_path: str,
    content_seal: _PdfMaterializationSeal | None = None,
) -> PdfMaterializationReceipt | None:
    if plan.import_format != "jpeg" or plan.strategy == "native":
        return None
    digest, size = content_seal or (
        _sha256_file(output_path),
        os.path.getsize(output_path),
    )
    return (
        digest,
        size,
        plan.page_index,
        plan.import_format,
        plan.source_identity.sha256,
    )


def _materialization_seal_matches(
    output_path: str,
    seal: _PdfMaterializationSeal,
) -> bool:
    digest = hashlib.sha256()
    size = 0
    try:
        with open(output_path, "rb") as staged:
            for chunk in iter(lambda: staged.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
    except OSError as exc:
        if _is_disk_space_error(exc):
            raise
        return False
    return size == seal[1] and digest.hexdigest() == seal[0]


def _is_jpeg_100_444(image: Image.Image) -> bool:
    return (
        image.format == "JPEG"
        and image.mode == "RGB"
        and JpegImagePlugin.get_sampling(image) == 0
        and bool(image.quantization)
        and all(value == 1 for table in image.quantization.values() for value in table)
    )


def _pixel_sha(image: Image.Image) -> str:
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    digest = hashlib.sha256()
    try:
        for top in range(0, rgb.height, 64):
            band = rgb.crop((0, top, rgb.width, min(top + 64, rgb.height)))
            try:
                digest.update(band.tobytes())
            finally:
                band.close()
        return digest.hexdigest()
    finally:
        if rgb is not image:
            rgb.close()


def _sample_sha(image: Image.Image) -> str:
    image.load()
    return _sha256_bytes(image.tobytes())


def _stat_signature(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
        int(getattr(stat, "st_dev", 0)),
        int(getattr(stat, "st_ino", 0)),
    )


def _source_identity(file_path: str) -> PdfSourceIdentity:
    try:
        before = os.stat(file_path)
    except OSError as exc:
        raise PdfImportError(
            "PDF_SOURCE_CHANGED", retryable=True, detail_code="source_stat_changed"
        ) from exc
    if int(before.st_size) > PDF_FILE_SIZE_LIMIT:
        raise PdfImportError("PDF_RESOURCE_LIMIT", detail_code="file_size_limit")

    digest = hashlib.sha256()
    try:
        with open(file_path, "rb") as source:
            while True:
                chunk = source.read(8 * 1024**2)
                if not chunk:
                    break
                digest.update(chunk)
        after = os.stat(file_path)
    except OSError as exc:
        raise PdfImportError(
            "PDF_SOURCE_CHANGED", retryable=True, detail_code="source_stat_changed"
        ) from exc
    if _stat_signature(before) != _stat_signature(after):
        raise PdfImportError(
            "PDF_SOURCE_CHANGED", retryable=True, detail_code="source_stat_changed"
        )
    size, mtime_ns, ctime_ns, device_id, file_id = _stat_signature(after)
    return PdfSourceIdentity(
        size=size,
        mtime_ns=mtime_ns,
        ctime_ns=ctime_ns,
        device_id=device_id,
        file_id=file_id,
        sha256=digest.hexdigest(),
    )


def _check_cancel(should_cancel: Callable[[], bool] | None) -> None:
    if callable(should_cancel) and should_cancel():
        raise OperationCancelledError("PDF import was cancelled.")


def _same_identity(left: PdfSourceIdentity, right: PdfSourceIdentity) -> bool:
    return left == right


def _close_entry(entry: _PdfCacheEntry) -> None:
    with entry.lock:
        for handle in (entry.pdfium_pdf, entry.pike_pdf):
            try:
                handle.close()
            except Exception:
                pass


def close_pdf_cache(file_path: str | None = None) -> None:
    global _CACHE_CLOSING, _CACHE_GENERATION
    entries: list[_PdfCacheEntry] = []
    with _CACHE_CONDITION:
        while _CACHE_CLOSING:
            _CACHE_CONDITION.wait()
        _CACHE_CLOSING = True
        _CACHE_GENERATION += 1
        if file_path is None:
            entries = list(_PDF_CACHE.values())
            _PDF_CACHE.clear()
        else:
            entry = _PDF_CACHE.pop(
                (PDF_PAGE_PLAN_SCHEMA, os.path.abspath(file_path)), None
            )
            if entry is not None:
                entries.append(entry)
        while _ACTIVE_SCANS:
            _CACHE_CONDITION.wait()
    try:
        for entry in entries:
            _close_entry(entry)
    finally:
        with _CACHE_CONDITION:
            _CACHE_CLOSING = False
            _CACHE_CONDITION.notify_all()


def _open_documents(file_path: str, identity: PdfSourceIdentity) -> _PdfCacheEntry:
    import pikepdf
    import pypdfium2 as pdfium

    pike_pdf = None
    pdfium_pdf = None
    try:
        pike_pdf = pikepdf.open(file_path)
    except pikepdf.PasswordError as exc:
        raise PdfImportError(
            "PDF_PASSWORD_REQUIRED", retryable=False, detail_code="password_required"
        ) from exc
    except Exception as exc:
        raise PdfImportError("PDF_PAGE_PLAN_FAILED", detail_code="page_scan_failed") from exc
    try:
        pdfium_pdf = pdfium.PdfDocument(file_path)
        try:
            pdfium_pdf.init_forms()
        except Exception as exc:
            raise PdfImportError(
                "PDF_PAGE_PLAN_FAILED", detail_code="page_scan_failed"
            ) from exc
        pike_count = len(pike_pdf.pages)
        pdfium_count = len(pdfium_pdf)
        if pike_count != pdfium_count:
            raise PdfImportError(
                "PDF_PAGE_PLAN_FAILED", detail_code="page_count_mismatch"
            )
        if pike_count <= 0:
            raise PdfImportError(
                "PDF_PAGE_PLAN_FAILED", detail_code="page_scan_failed"
            )
        if pike_count > PDF_PAGE_COUNT_LIMIT:
            raise PdfImportError("PDF_RESOURCE_LIMIT", detail_code="page_count_limit")
        return _PdfCacheEntry(
            path=file_path,
            identity=identity,
            pike_pdf=pike_pdf,
            pdfium_pdf=pdfium_pdf,
            plans={},
            lock=threading.RLock(),
        )
    except Exception as exc:
        if pdfium_pdf is not None:
            try:
                pdfium_pdf.close()
            except Exception:
                pass
        try:
            pike_pdf.close()
        except Exception:
            pass
        if isinstance(exc, PdfImportError):
            raise
        raise PdfImportError(
            "PDF_PAGE_PLAN_FAILED", detail_code="page_scan_failed"
        ) from exc


def _inherited(page_obj: object, key: str, default: object = None) -> object:
    current = page_obj
    visited: set[tuple[int, int]] = set()
    while current is not None:
        try:
            value = current.get(key)
        except Exception:
            value = None
        if value is not None:
            return value
        try:
            objgen = tuple(current.objgen)
            if objgen in visited:
                break
            visited.add(objgen)
        except Exception:
            pass
        try:
            current = current.get("/Parent")
        except Exception:
            current = None
    return default


def _number(value: object, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _box(value: object) -> tuple[float, float, float, float] | None:
    try:
        if value is None or len(value) != 4:
            return None
        left, bottom, right, top = (float(item) for item in value)
        if right <= left or top <= bottom:
            return None
        return left, bottom, right, top
    except Exception:
        return None


def _boxes_match(left: tuple[float, ...], right: tuple[float, ...]) -> bool:
    long_side = max(left[2] - left[0], left[3] - left[1], 1.0)
    tolerance = max(0.01, long_side * 0.0001)
    return all(abs(a - b) <= tolerance for a, b in zip(left, right))


def _intersection_area(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    return width * height


def _page_objects(pdfium_page: object) -> tuple[list[object], list[object]]:
    import pypdfium2.raw as pdfium_c

    objects: list[object] = []
    images: list[object] = []
    for page_object in pdfium_page.get_objects(max_depth=PDF_FORM_DEPTH_LIMIT):
        objects.append(page_object)
        if len(objects) > PDF_OBJECT_COUNT_LIMIT:
            raise PdfImportError("PDF_RESOURCE_LIMIT", detail_code="object_count_limit")
        if page_object.type == pdfium_c.FPDF_PAGEOBJ_IMAGE:
            images.append(page_object)
        if (
            page_object.type == pdfium_c.FPDF_PAGEOBJ_FORM
            and int(getattr(page_object, "level", 0)) >= PDF_FORM_DEPTH_LIMIT - 1
            and pdfium_c.FPDFFormObj_CountObjects(page_object) > 0
        ):
            raise PdfImportError("PDF_RESOURCE_LIMIT", detail_code="form_depth_limit")
    return objects, images


def _render_dimensions(
    page_size: tuple[float, float], user_unit: float, requested_dpi: float
) -> tuple[tuple[int, int], tuple[int, int], float, bool]:
    scale = requested_dpi * user_unit / 72.0
    raw_width = float(page_size[0]) * scale
    raw_height = float(page_size[1]) * scale
    requested_width = max(1, math.ceil(raw_width))
    requested_height = max(1, math.ceil(raw_height))
    decoded_bytes = requested_width * requested_height * 3
    ratios = [1.0]
    if requested_width * requested_height > PDF_RENDER_PIXEL_LIMIT:
        ratios.append(
            math.sqrt(PDF_RENDER_PIXEL_LIMIT / (requested_width * requested_height))
        )
    if requested_width > PDF_RENDER_LONG_SIDE_LIMIT:
        ratios.append(PDF_RENDER_LONG_SIDE_LIMIT / requested_width)
    if requested_height > PDF_RENDER_LONG_SIDE_LIMIT:
        ratios.append(PDF_RENDER_LONG_SIDE_LIMIT / requested_height)
    if decoded_bytes > PDF_DECODE_BUFFER_LIMIT:
        ratios.append(math.sqrt(PDF_DECODE_BUFFER_LIMIT / decoded_bytes))
    ratio = min(ratios)
    applied_width = max(1, math.ceil(raw_width * ratio))
    applied_height = max(1, math.ceil(raw_height * ratio))
    while (
        applied_width * applied_height > PDF_RENDER_PIXEL_LIMIT
        or max(applied_width, applied_height) > PDF_RENDER_LONG_SIDE_LIMIT
        or applied_width * applied_height * 3 > PDF_DECODE_BUFFER_LIMIT
    ):
        ratio *= 0.999999
        applied_width = max(1, math.ceil(raw_width * ratio))
        applied_height = max(1, math.ceil(raw_height * ratio))
    return (
        (requested_width, requested_height),
        (applied_width, applied_height),
        requested_dpi * ratio,
        ratio < 1.0,
    )


def _source_dimensions_are_safe(size: tuple[int, int]) -> bool:
    width, height = size
    return (
        width > 0
        and height > 0
        and width * height <= PDF_RENDER_PIXEL_LIMIT
        and max(width, height) <= PDF_RENDER_LONG_SIDE_LIMIT
        and width * height * 4 <= PDF_DECODE_BUFFER_LIMIT
    )


def _native_comparison_is_safe(
    size: tuple[int, int], mode: str, encoded_bytes: int
) -> bool:
    source_channels = {"1": 1, "L": 1, "RGB": 3, "CMYK": 4}.get(mode)
    if source_channels is None:
        return False
    converted_channels = 0 if mode == "RGB" else 3
    comparison_buffers = size[0] * size[1] * (
        source_channels + converted_channels + 11
    )
    hash_band_buffers = size[0] * min(size[1], 64) * 9
    return (
        encoded_bytes + comparison_buffers + hash_band_buffers
        <= PDF_DECODE_BUFFER_LIMIT
    )


def _requested_dpi(
    images: Iterable[object],
    visible_box: tuple[float, float, float, float],
    user_unit: float,
) -> float:
    page_area = (visible_box[2] - visible_box[0]) * (visible_box[3] - visible_box[1])
    candidates = [PDF_RENDER_BASE_DPI]
    for image in images:
        try:
            bounds = tuple(float(value) for value in image.get_bounds())
            if page_area <= 0 or _intersection_area(bounds, visible_box) / page_area < 0.05:
                continue
            px_width, px_height = image.get_px_size()
            a, b, c, d, _e, _f = image.get_matrix().get()
            width_units = math.hypot(float(a), float(b))
            height_units = math.hypot(float(c), float(d))
            if width_units <= 0 or height_units <= 0:
                continue
            dpi_x = int(px_width) * 72.0 / (user_unit * width_units)
            dpi_y = int(px_height) * 72.0 / (user_unit * height_units)
            if math.isfinite(dpi_x) and math.isfinite(dpi_y):
                candidates.append(max(dpi_x, dpi_y))
        except Exception:
            continue
    return max(candidates)


_STATE_ONLY_OPERATORS = {
    "w", "J", "j", "M", "d", "i", "G", "g", "RG", "rg", "K", "k",
    "CS", "cs", "SC", "SCN", "sc", "scn",
}


def _name(value: object) -> str:
    return str(value or "")


def _is_identity_extgstate(resources: object, gs_name: str) -> bool:
    try:
        ext_states = resources.get("/ExtGState")
        state = ext_states.get(gs_name) if ext_states is not None else None
        if state is None:
            return False
        allowed = {"/Type", "/BM", "/CA", "/ca", "/SMask"}
        if any(str(key) not in allowed for key in state.keys()):
            return False
        state_type = state.get("/Type")
        if state_type is not None and _name(state_type) != "/ExtGState":
            return False
        blend_mode = state.get("/BM")
        if blend_mode is not None and _name(blend_mode) != "/Normal":
            return False
        for key in ("/CA", "/ca"):
            alpha = state.get(key)
            if alpha is not None and abs(float(alpha) - 1.0) > 1e-12:
                return False
        soft_mask = state.get("/SMask")
        if soft_mask is not None and _name(soft_mask) != "/None":
            return False
        return True
    except Exception:
        return False


def _content_is_single_image(page: object, selected_name: str) -> bool:
    import pikepdf

    resources = _inherited(page.obj, "/Resources")
    if resources is None:
        return False
    depth = 0
    paints: list[str] = []
    try:
        instructions = pikepdf.parse_content_stream(page)
    except Exception:
        return False
    for instruction in instructions:
        operator = str(instruction.operator)
        operands = instruction.operands
        if operator == "q":
            depth += 1
        elif operator == "Q":
            depth -= 1
            if depth < 0:
                return False
        elif operator == "cm" or operator in _STATE_ONLY_OPERATORS:
            continue
        elif operator == "gs":
            if len(operands) != 1 or not _is_identity_extgstate(resources, str(operands[0])):
                return False
        elif operator == "Do":
            if len(operands) != 1:
                return False
            paints.append(str(operands[0]))
        else:
            return False
    return depth == 0 and paints == [selected_name]


def _filters(stream: object) -> list[str]:
    value = stream.get("/Filter")
    if value is None:
        return []
    try:
        if value._type_name == "array":
            return [str(item) for item in value]
    except Exception:
        pass
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    return [str(value)]


def _standard_colorspace(stream: object) -> str | None:
    value = stream.get("/ColorSpace")
    name = _name(value)
    return name if name in {"/DeviceGray", "/DeviceRGB", "/DeviceCMYK"} else None


def _icc_components(stream: object) -> int | None:
    try:
        colorspace = stream.get("/ColorSpace")
        if len(colorspace) != 2 or _name(colorspace[0]) != "/ICCBased":
            return None
        components = int(colorspace[1].get("/N", 0))
        return components if components in {1, 3, 4} else None
    except Exception:
        return None


def _color_context_requires_page_render(
    pike_pdf: object,
    page: object,
    stream: object,
    image: Image.Image | None = None,
) -> bool:
    try:
        output_intents = pike_pdf.Root.get("/OutputIntents")
        if output_intents is not None and len(output_intents):
            return True
        resources = _inherited(page.obj, "/Resources")
        color_spaces = resources.get("/ColorSpace") if resources is not None else None
        if color_spaces is not None and any(
            color_spaces.get(name) is not None
            for name in ("/DefaultGray", "/DefaultRGB", "/DefaultCMYK")
        ):
            return True
        if _icc_components(stream) is not None:
            return True
        return bool(image is not None and image.info.get("icc_profile"))
    except Exception:
        return True


def _default_decode(stream: object, components: int) -> bool:
    value = stream.get("/Decode")
    if value is None:
        return True
    try:
        values = [float(item) for item in value]
    except Exception:
        return False
    expected = [item for _ in range(components) for item in (0.0, 1.0)]
    return values == expected


def _image_dictionary_is_safe(stream: object, colorspace: str, bits: int) -> bool:
    try:
        if not _image_dictionary_keys_are_safe(stream):
            return False
        for key in ("/Mask", "/SMask", "/ImageMask"):
            if stream.get(key) is not None:
                return False
        components = {"/DeviceGray": 1, "/DeviceRGB": 3, "/DeviceCMYK": 4}[colorspace]
        if not _default_decode(stream, components):
            return False
        return bits in {1, 8}
    except Exception:
        return False


def _icc_image_dictionary_is_safe(stream: object, bits: int) -> bool:
    try:
        components = _icc_components(stream)
        if (
            components is None
            or bits != 8
            or not _image_dictionary_keys_are_safe(stream)
            or any(stream.get(key) is not None for key in ("/Mask", "/SMask", "/ImageMask"))
        ):
            return False
        return _default_decode(stream, components)
    except Exception:
        return False


def _jpx_without_declared_colorspace_is_safe(stream: object, bits: int) -> bool:
    try:
        if not _image_dictionary_keys_are_safe(stream):
            return False
        if stream.get("/ColorSpace") is not None:
            return False
        if any(stream.get(key) is not None for key in ("/Mask", "/SMask", "/ImageMask")):
            return False
        return stream.get("/Decode") is None and bits == 8
    except Exception:
        return False


_SAFE_IMAGE_DICTIONARY_KEYS = {
    "/Type",
    "/Subtype",
    "/Width",
    "/Height",
    "/ColorSpace",
    "/BitsPerComponent",
    "/Filter",
    "/DecodeParms",
    "/Length",
    "/DL",
    "/Decode",
    "/Mask",
    "/SMask",
    "/ImageMask",
    "/Metadata",
    "/StructParent",
    "/Name",
}


def _image_dictionary_keys_are_safe(stream: object) -> bool:
    try:
        if any(str(key) not in _SAFE_IMAGE_DICTIONARY_KEYS for key in stream.keys()):
            return False
        stream_type = stream.get("/Type")
        if stream_type is not None and _name(stream_type) != "/XObject":
            return False
        return _name(stream.get("/Subtype")) == "/Image"
    except Exception:
        return False


def _standalone_image(raw: bytes, expected_size: tuple[int, int]) -> Image.Image:
    image = Image.open(BytesIO(raw))
    if (
        image.size != expected_size
        or not _source_dimensions_are_safe(image.size)
        or not _native_comparison_is_safe(image.size, image.mode, len(raw))
    ):
        image.close()
        raise ValueError("unsafe source dimensions")
    image.load()
    return image


def _pdfium_image_rgb(pdfium_image: object) -> Image.Image:
    bitmap = pdfium_image.get_bitmap(render=False, scale_to_original=True)
    try:
        image = bitmap.to_pil()
        image.load()
        return image.convert("RGB")
    finally:
        try:
            bitmap.close()
        except Exception:
            pass


def _pdfium_page_rgb(
    pdfium_page: object, expected_size: tuple[int, int]
) -> Image.Image | None:
    page_width, page_height = (float(value) for value in pdfium_page.get_size())
    width, height = expected_size
    cross_left = width * page_height
    cross_right = height * page_width
    if (
        page_width <= 0
        or page_height <= 0
        or abs(cross_left - cross_right)
        > max(cross_left, cross_right) * PDF_GEOMETRY_RELATIVE_TOLERANCE
    ):
        return None
    bitmap = None
    with _RENDER_SEMAPHORE:
        try:
            bitmap = pdfium_page.render(
                scale=width / page_width,
                optimize_mode="print",
                draw_annots=False,
                fill_color=(255, 255, 255, 255),
                limit_image_cache=True,
                rev_byteorder=True,
            )
            image = bitmap.to_pil().convert("RGB")
            image.load()
            return image if image.size == expected_size else None
        finally:
            if bitmap is not None:
                try:
                    bitmap.close()
                except Exception:
                    pass


def _native_candidate(
    stream: object,
    pdfium_image: object,
    pdfium_page: object,
    pike_pdf: object,
    page: object,
) -> tuple[str, int, int, str, str, int, str] | None:
    filters = _filters(stream)
    if len(filters) != 1 or filters[0] not in {"/DCTDecode", "/JPXDecode"}:
        return None
    if stream.get("/DecodeParms") is not None:
        return None
    try:
        width = int(stream.get("/Width", 0))
        height = int(stream.get("/Height", 0))
        expected_size = (width, height)
        if (
            tuple(int(value) for value in pdfium_image.get_px_size()) != expected_size
            or not _source_dimensions_are_safe(expected_size)
        ):
            return None
        declared_length = int(stream.get("/Length", 0) or 0)
        if declared_length <= 0 or declared_length > PDF_DECODE_BUFFER_LIMIT:
            return None
        raw = bytes(stream.read_raw_bytes())
        if len(raw) > PDF_DECODE_BUFFER_LIMIT:
            return None
        standalone = _standalone_image(raw, expected_size)
        colorspace = _standard_colorspace(stream)
        icc_components = _icc_components(stream)
        if filters[0] == "/DCTDecode":
            if not raw.startswith(b"\xff\xd8\xff") or (colorspace is None and icc_components is None):
                return None
            bits = int(stream.get("/BitsPerComponent", 8))
            expected_mode = (
                {"/DeviceGray": "L", "/DeviceRGB": "RGB", "/DeviceCMYK": "CMYK"}[colorspace]
                if colorspace is not None
                else {1: "L", 3: "RGB", 4: "CMYK"}[icc_components]
            )
            if bits != 8 or standalone.mode != expected_mode:
                return None
            extension = ".jpg"
        else:
            jp2_magic = b"\x00\x00\x00\x0cjP  \r\n\x87\n"
            if raw.startswith(jp2_magic):
                extension = ".jp2"
            elif raw.startswith(b"\xffO\xffQ"):
                extension = ".j2k"
            else:
                return None
            if standalone.mode not in {"L", "RGB", "CMYK"}:
                return None
            bits = int(stream.get("/BitsPerComponent", 8))
            if bits != 8:
                return None
            if colorspace is not None or icc_components is not None:
                expected_mode = (
                    {"/DeviceGray": "L", "/DeviceRGB": "RGB", "/DeviceCMYK": "CMYK"}[colorspace]
                    if colorspace is not None
                    else {1: "L", 3: "RGB", 4: "CMYK"}[icc_components]
                )
                if standalone.mode != expected_mode:
                    return None
        standalone_hash = _pixel_sha(standalone)
        if _color_context_requires_page_render(pike_pdf, page, stream, standalone):
            pdfium_rgb = _pdfium_page_rgb(pdfium_page, expected_size)
            if pdfium_rgb is None:
                return None
        else:
            pdfium_rgb = _pdfium_image_rgb(pdfium_image)
        if pdfium_rgb.size != standalone.size or _pixel_sha(pdfium_rgb) != standalone_hash:
            return None
        return (
            extension,
            width,
            height,
            _sha256_bytes(raw),
            standalone_hash,
            len(raw),
            standalone.mode,
        )
    except Exception:
        return None
    finally:
        if "standalone" in locals():
            try:
                standalone.close()
            except Exception:
                pass
        if "pdfium_rgb" in locals() and pdfium_rgb is not None:
            try:
                pdfium_rgb.close()
            except Exception:
                pass


def _jpeg_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.convert("RGB").save(
        output,
        format="JPEG",
        quality=100,
        subsampling=0,
    )
    return output.getvalue()


def _lossless_candidate(
    stream: object,
) -> tuple[str, int, int, str, str, str] | None:
    import pikepdf

    colorspace = _standard_colorspace(stream)
    bits = int(stream.get("/BitsPerComponent", 0) or 0)
    if colorspace is None or not _image_dictionary_is_safe(stream, colorspace, bits):
        return None
    if not (
        (colorspace == "/DeviceGray" and bits in {1, 8})
        or (colorspace in {"/DeviceRGB", "/DeviceCMYK"} and bits == 8)
    ):
        return None
    try:
        image = pikepdf.PdfImage(stream).as_pil_image()
        image.load()
        allowed_modes = {"1", "L"} if colorspace == "/DeviceGray" else {
            "/DeviceRGB": {"RGB"}, "/DeviceCMYK": {"CMYK"}
        }[colorspace]
        if image.mode not in allowed_modes or image.mode == "CMYK":
            return None
        return (
            ".png",
            image.width,
            image.height,
            _pixel_sha(image),
            _sample_sha(image),
            image.mode,
        )
    except Exception:
        return None


def _direct_geometry_is_safe(
    pike_pdf: object,
    page: object,
    pdfium_image: object,
    visible_box: tuple[float, float, float, float],
    media_box: tuple[float, float, float, float],
    crop_box: tuple[float, float, float, float],
    pixel_size: tuple[int, int],
    user_unit: float,
    rotation: int,
) -> bool:
    if rotation != 0 or abs(user_unit - 1.0) > 1e-12 or not _boxes_match(media_box, crop_box):
        return False
    try:
        if (
            page.obj.get("/Annots") is not None
            or page.obj.get("/Group") is not None
            or pike_pdf.Root.get("/AcroForm") is not None
        ):
            return False
        bounds = tuple(float(value) for value in pdfium_image.get_bounds())
        if not _boxes_match(bounds, visible_box):
            return False
        pixel_width, pixel_height = pixel_size
        page_width = visible_box[2] - visible_box[0]
        page_height = visible_box[3] - visible_box[1]
        cross_left = pixel_width * page_height
        cross_right = pixel_height * page_width
        if (
            abs(cross_left - cross_right)
            > max(cross_left, cross_right) * PDF_GEOMETRY_RELATIVE_TOLERANCE
        ):
            return False
        a, b, c, d, _e, _f = (float(value) for value in pdfium_image.get_matrix().get())
        return (
            a > 0
            and d > 0
            and abs(b) <= abs(a) * PDF_GEOMETRY_RELATIVE_TOLERANCE
            and abs(c) <= abs(d) * PDF_GEOMETRY_RELATIVE_TOLERANCE
        )
    except Exception:
        return False


def _scan_page(
    entry: _PdfCacheEntry,
    page_index: int,
    import_format: str,
) -> PdfPagePlan:
    page = entry.pike_pdf.pages[page_index]
    pdfium_page = entry.pdfium_pdf[page_index]
    try:
        media_box = _box(_inherited(page.obj, "/MediaBox"))
        crop_box = _box(_inherited(page.obj, "/CropBox", media_box))
        if media_box is None or crop_box is None:
            raise PdfImportError(
                "PDF_PAGE_PLAN_FAILED", page_index=page_index, detail_code="page_scan_failed"
            )
        user_unit = _number(_inherited(page.obj, "/UserUnit", 1), 1.0)
        if not math.isfinite(user_unit) or user_unit <= 0 or user_unit > 75_000:
            raise PdfImportError(
                "PDF_RESOURCE_LIMIT", page_index=page_index, detail_code="invalid_user_unit"
            )
        rotation = int(_number(_inherited(page.obj, "/Rotate", 0), 0)) % 360
        objects, pdfium_images = _page_objects(pdfium_page)
        strategy = "render"
        extension = ".jpg" if import_format == "jpeg" else ".png"
        encoded_sha = None
        pixel_sha = None
        sample_sha = None
        source_mode = None
        encoded_size = None
        xobject_name = None
        reason = "render_required"
        lossless_stream = None

        pike_images = list(page.images.items())
        if (
            len(objects) == 1
            and len(pdfium_images) == 1
            and len(pike_images) == 1
        ):
            name, stream = pike_images[0]
            selected_name = str(name)
            pdfium_image = pdfium_images[0]
            try:
                pike_size = (int(stream.get("/Width", 0)), int(stream.get("/Height", 0)))
                pdfium_size = tuple(int(value) for value in pdfium_image.get_px_size())
            except Exception:
                pike_size = (0, 0)
                pdfium_size = (-1, -1)
            if (
                pike_size == pdfium_size
                and pike_size[0] > 0
                and _source_dimensions_are_safe(pike_size)
                and _content_is_single_image(page, selected_name)
                and _direct_geometry_is_safe(
                    entry.pike_pdf,
                    page,
                    pdfium_image,
                    crop_box,
                    media_box,
                    crop_box,
                    pike_size,
                    user_unit,
                    rotation,
                )
            ):
                colorspace = _standard_colorspace(stream)
                bits = int(stream.get("/BitsPerComponent", 8) or 8)
                dictionary_safe = (
                    colorspace is not None
                    and _image_dictionary_is_safe(stream, colorspace, bits)
                ) or _icc_image_dictionary_is_safe(stream, bits)
                filters = _filters(stream)
                if (
                    not dictionary_safe
                    and filters == ["/JPXDecode"]
                    and _jpx_without_declared_colorspace_is_safe(stream, bits)
                ):
                    dictionary_safe = True
                if dictionary_safe:
                    if filters in (["/DCTDecode"], ["/JPXDecode"]):
                        native = _native_candidate(
                            stream, pdfium_image, pdfium_page, entry.pike_pdf, page
                        )
                        if native is not None:
                            (
                                extension, width, height, encoded_sha, pixel_sha,
                                encoded_size, source_mode,
                            ) = native
                            strategy = "native"
                            reason = "safe_native_image"
                            xobject_name = selected_name
                    elif (
                        not _color_context_requires_page_render(
                            entry.pike_pdf, page, stream
                        )
                    ):
                        lossless_stream = (stream, selected_name)

        if strategy == "native":
            requested_dpi = PDF_RENDER_BASE_DPI
            applied_dpi = PDF_RENDER_BASE_DPI
            requested_size = (width, height)
            render_size = (width, height)
            cap_applied = False
        else:
            page_size = tuple(float(value) for value in pdfium_page.get_size())
            requested_dpi = _requested_dpi(pdfium_images, crop_box, user_unit)
            requested_size, render_size, applied_dpi, cap_applied = _render_dimensions(
                page_size, user_unit, requested_dpi
            )
            width, height = render_size
            if lossless_stream is not None and not cap_applied:
                stream, selected_name = lossless_stream
                lossless = _lossless_candidate(stream)
                if lossless is not None:
                    (
                        extension, width, height, pixel_sha, sample_sha, source_mode,
                    ) = lossless
                    if import_format == "jpeg":
                        extension = ".jpg"
                    strategy = "lossless"
                    reason = "safe_lossless_image"
                    xobject_name = selected_name
            if cap_applied:
                reason = "resource_cap"

        return PdfPagePlan(
            page_index=page_index,
            strategy=strategy,
            extension=extension,
            width=width,
            height=height,
            encoded_sha256=encoded_sha,
            canonical_pixel_sha256=pixel_sha,
            sample_sha256=sample_sha,
            source_mode=source_mode,
            encoded_size=encoded_size,
            requested_dpi=requested_dpi,
            applied_dpi=applied_dpi,
            requested_size=requested_size,
            render_size=render_size,
            cap_applied=cap_applied and strategy == "render",
            reason=reason,
            xobject_name=xobject_name,
            source_identity=entry.identity,
            import_format=import_format,
        )
    except PdfImportError:
        raise
    except Exception as exc:
        raise PdfImportError(
            "PDF_PAGE_PLAN_FAILED", page_index=page_index, detail_code="page_scan_failed"
        ) from exc
    finally:
        try:
            pdfium_page.close()
        except Exception:
            pass


def _plans_for_format(entry: _PdfCacheEntry, import_format: str) -> list[PdfPagePlan]:
    plans = entry.plans.get(import_format)
    if plans is None:
        plans = tuple(
            _scan_page(entry, page_index, import_format)
            for page_index in range(len(entry.pike_pdf.pages))
        )
        entry.plans[import_format] = plans
    return list(plans)


@contextmanager
def _borrow_pdf_entry(file_path: str, identity: PdfSourceIdentity):
    global _ACTIVE_SCANS
    abs_path = os.path.abspath(file_path)
    cache_key = (PDF_PAGE_PLAN_SCHEMA, abs_path)
    stale_entry = None
    entry = None
    new_entry = False
    completed = False
    with _CACHE_CONDITION:
        while _CACHE_CLOSING:
            _CACHE_CONDITION.wait()
        generation = _CACHE_GENERATION
        _ACTIVE_SCANS += 1
        cached = _PDF_CACHE.get(cache_key)
        if cached is not None and _same_identity(cached.identity, identity):
            _PDF_CACHE.move_to_end(cache_key)
            cached.lock.acquire()
            entry = cached
        elif cached is not None:
            stale_entry = _PDF_CACHE.pop(cache_key)
    try:
        if stale_entry is not None:
            _close_entry(stale_entry)
        if entry is None:
            entry = _open_documents(abs_path, identity)
            new_entry = True
            entry.lock.acquire()
        yield entry
        completed = True
    finally:
        if entry is not None:
            entry.lock.release()
        evicted: list[_PdfCacheEntry] = []
        close_new_entry = False
        if new_entry and completed:
            with _CACHE_CONDITION:
                cache_entry = generation == _CACHE_GENERATION and not _CACHE_CLOSING
                if cache_entry:
                    replaced = _PDF_CACHE.pop(cache_key, None)
                    if replaced is not None and replaced is not entry:
                        evicted.append(replaced)
                    _PDF_CACHE[cache_key] = entry
                    while len(_PDF_CACHE) > PDF_CACHE_LIMIT:
                        _path, old_entry = _PDF_CACHE.popitem(last=False)
                        evicted.append(old_entry)
                else:
                    close_new_entry = True
            for old_entry in evicted:
                _close_entry(old_entry)
            if close_new_entry:
                _close_entry(entry)
        elif new_entry and entry is not None:
            _close_entry(entry)
        with _CACHE_CONDITION:
            _ACTIVE_SCANS -= 1
            _CACHE_CONDITION.notify_all()


def scan_pdf(
    file_path: str,
    import_format: str = "png",
) -> tuple[PdfSourceIdentity, list[PdfPagePlan]]:
    abs_path = os.path.abspath(file_path)
    import_format = normalize_pdf_import_format(import_format)
    identity = _source_identity(abs_path)
    with _borrow_pdf_entry(abs_path, identity) as entry:
        plans = _plans_for_format(entry, import_format)
    return identity, plans


def scan_pdf_page(
    file_path: str,
    page_index: int = 0,
    import_format: str = "png",
) -> tuple[PdfSourceIdentity, int, PdfPagePlan]:
    abs_path = os.path.abspath(file_path)
    import_format = normalize_pdf_import_format(import_format)
    identity = _source_identity(abs_path)
    with _borrow_pdf_entry(abs_path, identity) as entry:
        page_count = len(entry.pike_pdf.pages)
        if page_index < 0 or page_index >= page_count:
            raise PdfImportError(
                "PDF_PAGE_PLAN_FAILED",
                page_index=page_index,
                detail_code="page_index_invalid",
            )
        plans = entry.plans.get(import_format)
        plan = (
            plans[page_index]
            if plans is not None
            else _scan_page(entry, page_index, import_format)
        )
    return identity, page_count, plan


@contextmanager
def _entry_for_plan(file_path: str, plan: PdfPagePlan):
    if plan.schema_version != PDF_PAGE_PLAN_SCHEMA:
        raise PdfImportError(
            "PDF_SOURCE_CHANGED", page_index=plan.page_index,
            retryable=True, detail_code="plan_schema_mismatch"
        )
    abs_path = os.path.abspath(file_path)
    identity = _source_identity(abs_path)
    if not _same_identity(identity, plan.source_identity):
        raise PdfImportError(
            "PDF_SOURCE_CHANGED", page_index=plan.page_index,
            retryable=True, detail_code="plan_source_mismatch"
        )
    with _borrow_pdf_entry(abs_path, identity) as entry:
        if plan.page_index < 0 or plan.page_index >= len(entry.pike_pdf.pages):
            raise PdfImportError(
                "PDF_PAGE_MATERIALIZATION_FAILED",
                page_index=plan.page_index,
                detail_code="page_index_invalid",
            )
        plans = entry.plans.get(plan.import_format)
        actual_plan = (
            plans[plan.page_index]
            if plans is not None
            else _scan_page(entry, plan.page_index, plan.import_format)
        )
        if actual_plan != plan:
            raise PdfImportError(
                "PDF_SOURCE_CHANGED", page_index=plan.page_index,
                retryable=True, detail_code="plan_source_mismatch"
            )
        yield entry


def _plan_stream(entry: _PdfCacheEntry, plan: PdfPagePlan) -> object:
    if plan.page_index < 0 or plan.page_index >= len(entry.pike_pdf.pages):
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="page_index_invalid"
        )
    page = entry.pike_pdf.pages[plan.page_index]
    for name, stream in page.images.items():
        if str(name) == plan.xobject_name:
            return stream
    raise PdfImportError(
        "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
        detail_code="output_validation_failed"
    )


def _write_native(
    entry: _PdfCacheEntry,
    plan: PdfPagePlan,
    output_path: str,
    should_cancel: Callable[[], bool] | None = None,
) -> None:
    try:
        _check_cancel(should_cancel)
        raw = bytes(_plan_stream(entry, plan).read_raw_bytes())
        _check_cancel(should_cancel)
        if _sha256_bytes(raw) != plan.encoded_sha256:
            raise ValueError("encoded mismatch")
        image = _standalone_image(raw, (plan.width, plan.height))
        _check_cancel(should_cancel)
        if image.size != (plan.width, plan.height) or _pixel_sha(image) != plan.canonical_pixel_sha256:
            raise ValueError("pixel mismatch")
        _check_cancel(should_cancel)
        with open(output_path, "wb") as output:
            output.write(raw)
        _check_cancel(should_cancel)
    except (PdfImportError, OperationCancelledError):
        raise
    except Exception as exc:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="native_validation_failed"
        ) from exc


def _write_lossless(
    entry: _PdfCacheEntry,
    plan: PdfPagePlan,
    output_path: str,
    should_cancel: Callable[[], bool] | None = None,
) -> None:
    import pikepdf

    try:
        _check_cancel(should_cancel)
        source = pikepdf.PdfImage(_plan_stream(entry, plan)).as_pil_image()
        source.load()
        _check_cancel(should_cancel)
        if (
            source.mode != plan.source_mode
            or source.size != (plan.width, plan.height)
            or _sample_sha(source) != plan.sample_sha256
            or _pixel_sha(source) != plan.canonical_pixel_sha256
        ):
            raise ValueError("source mismatch")
        _check_cancel(should_cancel)
        if plan.import_format == "jpeg":
            encoded = _jpeg_bytes(source)
            with open(output_path, "wb") as output:
                output.write(encoded)
        else:
            source.save(output_path, format="PNG", compress_level=6)
        _check_cancel(should_cancel)
    except (PdfImportError, OperationCancelledError):
        raise
    except Exception as exc:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="lossless_validation_failed"
        ) from exc


def _write_render(
    entry: _PdfCacheEntry,
    plan: PdfPagePlan,
    output_path: str,
    should_cancel: Callable[[], bool] | None = None,
) -> None:
    try:
        _check_cancel(should_cancel)
        with _RENDER_SEMAPHORE:
            _check_cancel(should_cancel)
            pdfium_page = entry.pdfium_pdf[plan.page_index]
            try:
                user_unit = plan.source_identity and _number(
                    _inherited(entry.pike_pdf.pages[plan.page_index].obj, "/UserUnit", 1), 1.0
                )
                scale = plan.applied_dpi * float(user_unit) / 72.0
                bitmap = pdfium_page.render(
                    scale=scale,
                    optimize_mode="print",
                    draw_annots=True,
                    fill_color=(255, 255, 255, 255),
                    limit_image_cache=True,
                    rev_byteorder=True,
                )
                try:
                    _check_cancel(should_cancel)
                    image = bitmap.to_pil().convert("RGB")
                    image.load()
                    _check_cancel(should_cancel)
                finally:
                    try:
                        bitmap.close()
                    except Exception:
                        pass
                if image.size != plan.render_size:
                    raise ValueError("render size mismatch")
                _check_cancel(should_cancel)
                if plan.import_format == "jpeg":
                    image.save(
                        output_path,
                        format="JPEG",
                        quality=100,
                        subsampling=0,
                    )
                else:
                    image.save(output_path, format="PNG", compress_level=6)
                _check_cancel(should_cancel)
            finally:
                try:
                    pdfium_page.close()
                except Exception:
                    pass
    except OperationCancelledError:
        raise
    except Exception as exc:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="render_failed"
        ) from exc


def _validate_materialized_image(plan: PdfPagePlan, image: Image.Image) -> bool:
    image.load()
    if image.size != (plan.width, plan.height):
        return False
    if plan.import_format == "jpeg":
        return plan.extension == ".jpg" and _is_jpeg_100_444(image)
    if plan.strategy == "lossless":
        return (
            image.mode == plan.source_mode
            and _sample_sha(image) == plan.sample_sha256
            and _pixel_sha(image) == plan.canonical_pixel_sha256
        )
    return image.mode == "RGB" and image.size == plan.render_size


def validate_materialized_page(
    plan: PdfPagePlan,
    output_path: str,
    receipt: PdfMaterializationReceipt | None = None,
) -> bool:
    try:
        if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
            return False
        if receipt is not None and (
            receipt[2:] != (
                plan.page_index,
                plan.import_format,
                plan.source_identity.sha256,
            )
            or os.path.getsize(output_path) != receipt[1]
            or _sha256_file(output_path) != receipt[0]
        ):
            return False
        if plan.strategy == "native":
            with open(output_path, "rb") as source:
                raw = source.read()
            if _sha256_bytes(raw) != plan.encoded_sha256:
                return False
            image = _standalone_image(raw, (plan.width, plan.height))
            return (
                image.size == (plan.width, plan.height)
                and _pixel_sha(image) == plan.canonical_pixel_sha256
            )
        with Image.open(output_path) as image:
            if not _validate_materialized_image(plan, image):
                return False
        return (
            plan.import_format != "jpeg"
            or plan.encoded_sha256 is None
            or _sha256_file(output_path) == plan.encoded_sha256
        )
    except Exception:
        return False


def _validate_staged_materialization(
    plan: PdfPagePlan,
    output_path: str,
) -> _PdfMaterializationSeal | None:
    try:
        with open(output_path, "rb") as staged:
            before = os.fstat(staged.fileno())
            if before.st_size <= 0:
                return None
            if plan.strategy == "native":
                if (
                    plan.encoded_size is None
                    or before.st_size != plan.encoded_size
                    or before.st_size > PDF_DECODE_BUFFER_LIMIT
                ):
                    return None
                raw = staged.read(plan.encoded_size + 1)
                raw_sha256 = _sha256_bytes(raw)
                if len(raw) != plan.encoded_size or raw_sha256 != plan.encoded_sha256:
                    return None
                image = _standalone_image(raw, (plan.width, plan.height))
                try:
                    if (
                        image.size != (plan.width, plan.height)
                        or _pixel_sha(image) != plan.canonical_pixel_sha256
                    ):
                        return None
                finally:
                    image.close()
                after = os.fstat(staged.fileno())
                if _stat_signature(before) != _stat_signature(after):
                    return None
                return raw_sha256, len(raw)

            with Image.open(staged) as image:
                if not _validate_materialized_image(plan, image):
                    return None
            staged.seek(0)
            digest = hashlib.sha256()
            size = 0
            for chunk in iter(lambda: staged.read(1024 * 1024), b""):
                size += len(chunk)
                digest.update(chunk)
            after = os.fstat(staged.fileno())
            if (
                size != before.st_size
                or _stat_signature(before) != _stat_signature(after)
            ):
                return None
            actual_sha256 = digest.hexdigest()
            if plan.encoded_sha256 is not None and actual_sha256 != plan.encoded_sha256:
                return None
            return actual_sha256, size
    except OSError as exc:
        if _is_disk_space_error(exc):
            raise
        return None
    except Exception:
        return None


def _materialize_exact(
    entry: _PdfCacheEntry,
    plan: PdfPagePlan,
    output_path: str,
    should_cancel: Callable[[], bool] | None = None,
) -> _PdfMaterializationSeal:
    _check_cancel(should_cancel)
    if plan.strategy == "native":
        _write_native(entry, plan, output_path, should_cancel)
    elif plan.strategy == "lossless":
        _write_lossless(entry, plan, output_path, should_cancel)
    elif plan.strategy == "render":
        _write_render(entry, plan, output_path, should_cancel)
    else:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="output_validation_failed"
        )
    _check_cancel(should_cancel)
    try:
        seal = _validate_staged_materialization(plan, output_path)
    except OSError as exc:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="output_validation_failed"
        ) from exc
    if seal is None:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="output_validation_failed"
        )
    return seal


def materialize_page(
    file_path: str,
    plan: PdfPagePlan,
    output_path: str,
) -> PdfMaterializationReceipt | None:
    output_path = os.path.abspath(output_path)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".pdf_page_", suffix=plan.extension, dir=output_dir)
    os.close(fd)
    try:
        with _entry_for_plan(os.path.abspath(file_path), plan) as entry:
            seal = _materialize_exact(entry, plan, temp_path)
        receipt = _materialization_receipt(plan, temp_path, seal)
        if not _materialization_seal_matches(temp_path, seal):
            raise PdfImportError(
                "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
                detail_code="output_validation_failed"
            )
        os.replace(temp_path, output_path)
    except PdfImportError:
        raise
    except Exception as exc:
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
            detail_code="publish_failed"
        ) from exc
    finally:
        try:
            if os.path.exists(temp_path):
                os.remove(temp_path)
        except OSError:
            pass
    return receipt


def materialize_transaction(
    file_path: str,
    items: list[
        tuple[PdfPagePlan, str]
        | tuple[PdfPagePlan, str, PdfMaterializationReceipt | None]
    ],
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, PdfMaterializationReceipt]:
    if not items:
        return {}
    normalized_items = [
        (item[0], item[1], item[2] if len(item) == 3 else None)
        for item in items
    ]
    abs_path = os.path.abspath(file_path)
    _check_cancel(should_cancel)
    staging_dir: str | None = None
    staged: list[
        tuple[PdfPagePlan, str, str, PdfMaterializationReceipt | None, _PdfMaterializationSeal]
    ] = []
    published: list[str] = []
    receipts: dict[str, PdfMaterializationReceipt] = {}
    try:
        with _entry_for_plan(abs_path, normalized_items[0][0]) as entry:
            for import_format in {plan.import_format for plan, _output_path, _receipt in normalized_items}:
                _plans_for_format(entry, import_format)
            for plan, _output_path, _receipt in normalized_items:
                plans = entry.plans.get(plan.import_format, ())
                if (
                    not _same_identity(plan.source_identity, entry.identity)
                    or plan.page_index < 0
                    or plan.page_index >= len(plans)
                    or plans[plan.page_index] != plan
                ):
                    raise PdfImportError(
                        "PDF_SOURCE_CHANGED", page_index=plan.page_index,
                        retryable=True, detail_code="plan_source_mismatch"
                    )

            pending: list[tuple[PdfPagePlan, str]] = []
            for plan, output_path, existing_receipt in normalized_items:
                _check_cancel(should_cancel)
                destination = os.path.abspath(output_path)
                if not os.path.exists(destination):
                    pending.append((plan, destination))
                    continue
                receipt_required = plan.import_format == "jpeg" and plan.strategy != "native"
                if (
                    receipt_required
                    and existing_receipt is None
                ) or not validate_materialized_page(plan, destination, existing_receipt):
                    raise PdfImportError(
                        "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
                        detail_code="output_validation_failed"
                    )
                if existing_receipt is not None:
                    receipts[destination] = existing_receipt

            if not pending:
                return receipts

            parent = os.path.dirname(pending[0][1])
            try:
                os.makedirs(parent, exist_ok=True)
                staging_dir = tempfile.mkdtemp(prefix=".pdf_staging_", dir=parent)
            except OSError as exc:
                if _is_disk_space_error(exc):
                    raise _disk_space_import_error() from exc
                raise PdfImportError(
                    "PDF_PAGE_MATERIALIZATION_FAILED", detail_code="publish_failed"
                ) from exc

            for sequence, (plan, destination) in enumerate(pending):
                _check_cancel(should_cancel)
                stage_path = os.path.join(staging_dir, f"{sequence + 1:06d}{plan.extension}")
                seal = _materialize_exact(entry, plan, stage_path, should_cancel)
                generated_receipt = _materialization_receipt(plan, stage_path, seal)
                staged.append((plan, stage_path, destination, generated_receipt, seal))
            for plan, stage_path, destination, generated_receipt, seal in staged:
                _check_cancel(should_cancel)
                if os.path.exists(destination):
                    existing_receipt = receipts.get(destination)
                    receipt_required = plan.import_format == "jpeg" and plan.strategy != "native"
                    if (
                        (not receipt_required or existing_receipt is not None)
                        and validate_materialized_page(plan, destination, existing_receipt)
                    ):
                        if existing_receipt is not None:
                            receipts[destination] = existing_receipt
                        continue
                    raise PdfImportError(
                        "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
                        detail_code="output_validation_failed"
                    )
                os.makedirs(os.path.dirname(destination), exist_ok=True)
                if not _materialization_seal_matches(stage_path, seal):
                    raise PdfImportError(
                        "PDF_PAGE_MATERIALIZATION_FAILED", page_index=plan.page_index,
                        detail_code="output_validation_failed"
                    )
                os.replace(stage_path, destination)
                published.append(destination)
                if generated_receipt is not None:
                    receipts[destination] = generated_receipt
    except (PdfImportError, OperationCancelledError) as exc:
        for destination in published:
            try:
                os.remove(destination)
            except OSError:
                pass
        if _is_disk_space_error(exc):
            raise _disk_space_import_error() from exc
        raise
    except Exception as exc:
        for destination in published:
            try:
                os.remove(destination)
            except OSError:
                pass
        if _is_disk_space_error(exc):
            raise _disk_space_import_error() from exc
        raise PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", detail_code="publish_failed"
        ) from exc
    finally:
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)
    return receipts
