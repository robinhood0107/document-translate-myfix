from __future__ import annotations

import hashlib
import msgpack
import os
import shutil
import sqlite3
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from modules.utils.automatic_output import default_project_output_preferences
from modules.utils.file_handler import FileHandler, get_prepared_path_source

from .project_state import close_state_store, save_state_to_proj_file
from .project_types import (
    PROJECT_FILE_EXT,
    PROJECT_KIND_SERIES,
    SERIES_PROJECT_FILE_EXT,
    is_single_project_file,
)


SERIES_PROJECT_FORMAT_VERSION = 1

SERIES_QUEUE_STATUS_PENDING = "pending"
SERIES_QUEUE_STATUS_RUNNING = "running"
SERIES_QUEUE_STATUS_DONE = "done"
SERIES_QUEUE_STATUS_FAILED = "failed"
SERIES_QUEUE_STATUS_SKIPPED = "skipped"

SERIES_QUEUE_STATE_IDLE = "idle"
SERIES_QUEUE_STATE_RUNNING = "running"
SERIES_QUEUE_STATE_PAUSED = "paused"

SERIES_SOURCE_KIND_FILE = "source_file"
SERIES_SOURCE_KIND_CTPR = "ctpr_import"

SUPPORTED_SERIES_SOURCE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".bmp",
    ".jp2",
    ".j2k",
    ".jpf",
    ".jpx",
    ".j2c",
    ".psd",
    ".pdf",
    ".epub",
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".cbz",
    ".cbr",
    ".cb7",
    ".cbt",
    PROJECT_FILE_EXT,
}

_UNSET = object()

# "이 필드는 건드리지 않는다"를 뜻하는 sentinel 의 공개 이름. 호출자가 자기
# 모듈에서 별도 `object()` 를 만들어 쓰면 sentinel 동일성 비교가 깨져,
# 생략한 인자가 "빈 값이 주어졌다"로 잘못 해석된다.
SERIES_FIELD_UNSET = _UNSET

_TRANSLATOR_ALIASES = {
    "gemma_local": "Custom Local Server(Gemma)",
    "Custom Local Server": "Custom Local Server(Gemma)",
    "사용자 지정 로컬 서버": "Custom Local Server(Gemma)",
    "사용자 지정 로컬 서버(Gemma)": "Custom Local Server(Gemma)",
}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _hash_stream(handle) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


def _configure_connection(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA temp_store=MEMORY")


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS series_manifest (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            manifest_blob BLOB NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS series_items (
            series_item_id TEXT PRIMARY KEY,
            item_blob BLOB NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS embedded_projects (
            project_hash TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            project_size INTEGER NOT NULL,
            project_blob BLOB NOT NULL
        )
        """
    )


def default_series_settings() -> dict[str, object]:
    return {
        "queue_failure_policy": "stop",
        "retry_count": 0,
        "retry_delay_sec": 0,
        "auto_open_failed_child": True,
        "resume_from_first_incomplete": True,
        "return_to_series_after_completion": True,
    }


def normalize_series_settings(data: dict[str, object] | None) -> dict[str, object]:
    merged = dict(default_series_settings())
    if isinstance(data, dict):
        merged.update(data)
    merged["queue_failure_policy"] = str(
        merged.get("queue_failure_policy") or "stop"
    ).strip().lower() or "stop"
    if merged["queue_failure_policy"] not in {"stop", "skip", "retry"}:
        merged["queue_failure_policy"] = "stop"
    merged["retry_count"] = max(0, int(merged.get("retry_count", 0) or 0))
    merged["retry_delay_sec"] = max(0, int(merged.get("retry_delay_sec", 0) or 0))
    merged["auto_open_failed_child"] = bool(merged.get("auto_open_failed_child", True))
    merged["resume_from_first_incomplete"] = bool(
        merged.get("resume_from_first_incomplete", True)
    )
    merged["return_to_series_after_completion"] = bool(
        merged.get("return_to_series_after_completion", True)
    )
    return merged


def default_series_run_summary() -> dict[str, object]:
    return {
        "done_count": 0,
        "failed_count": 0,
        "skipped_count": 0,
        "duration_sec": None,
        "started_at": None,
        "finished_at": None,
    }


def normalize_series_run_summary(data: dict[str, object] | None) -> dict[str, object]:
    merged = dict(default_series_run_summary())
    if isinstance(data, dict):
        merged.update(data)
    merged["done_count"] = max(0, int(merged.get("done_count", 0) or 0))
    merged["failed_count"] = max(0, int(merged.get("failed_count", 0) or 0))
    merged["skipped_count"] = max(0, int(merged.get("skipped_count", 0) or 0))
    duration = merged.get("duration_sec")
    merged["duration_sec"] = None if duration in (None, "") else max(0, int(duration))
    merged["started_at"] = str(merged.get("started_at") or "").strip() or None
    merged["finished_at"] = str(merged.get("finished_at") or "").strip() or None
    return merged


def default_series_queue_runtime() -> dict[str, object]:
    return {
        "queue_state": SERIES_QUEUE_STATE_IDLE,
        "pause_requested": False,
        "pending_item_ids": [],
        "active_item_id": None,
        "completed_item_ids": [],
        "failed_item_ids": [],
        "skipped_item_ids": [],
        "failed_item_id": None,
        "retry_remaining_by_item": {},
        "last_run_started_at": None,
        "last_run_finished_at": None,
        "last_run_summary": default_series_run_summary(),
    }


def normalize_series_queue_runtime(data: dict[str, object] | None) -> dict[str, object]:
    merged = dict(default_series_queue_runtime())
    if isinstance(data, dict):
        merged.update(data)
    queue_state = str(merged.get("queue_state") or SERIES_QUEUE_STATE_IDLE).strip().lower()
    if queue_state not in {
        SERIES_QUEUE_STATE_IDLE,
        SERIES_QUEUE_STATE_RUNNING,
        SERIES_QUEUE_STATE_PAUSED,
    }:
        queue_state = SERIES_QUEUE_STATE_IDLE
    merged["queue_state"] = queue_state
    merged["pause_requested"] = bool(merged.get("pause_requested", False))
    merged["pending_item_ids"] = [
        str(item_id)
        for item_id in list(merged.get("pending_item_ids") or [])
        if str(item_id or "").strip()
    ]
    merged["active_item_id"] = str(merged.get("active_item_id") or "").strip() or None
    merged["completed_item_ids"] = [
        str(item_id)
        for item_id in list(merged.get("completed_item_ids") or [])
        if str(item_id or "").strip()
    ]
    merged["failed_item_ids"] = [
        str(item_id)
        for item_id in list(merged.get("failed_item_ids") or [])
        if str(item_id or "").strip()
    ]
    merged["skipped_item_ids"] = [
        str(item_id)
        for item_id in list(merged.get("skipped_item_ids") or [])
        if str(item_id or "").strip()
    ]
    merged["failed_item_id"] = str(merged.get("failed_item_id") or "").strip() or None
    retry_remaining = {}
    for item_id, remaining in dict(merged.get("retry_remaining_by_item") or {}).items():
        clean_id = str(item_id or "").strip()
        if not clean_id:
            continue
        retry_remaining[clean_id] = max(0, int(remaining or 0))
    merged["retry_remaining_by_item"] = retry_remaining
    merged["last_run_started_at"] = str(merged.get("last_run_started_at") or "").strip() or None
    merged["last_run_finished_at"] = str(merged.get("last_run_finished_at") or "").strip() or None
    merged["last_run_summary"] = normalize_series_run_summary(
        merged.get("last_run_summary")
        if isinstance(merged.get("last_run_summary"), dict)
        else None
    )
    return merged


def default_series_global_settings() -> dict[str, object]:
    return {
        "source_language": "",
        "target_language": "",
        "ocr": "",
        "translator": "",
        "workflow_mode": "",
        "use_gpu": True,
        "export_settings": {},
        "render_settings": {},
    }


def normalize_series_global_settings(data: dict[str, object] | None) -> dict[str, object]:
    merged = dict(default_series_global_settings())
    if isinstance(data, dict):
        merged.update(data)
    merged["source_language"] = str(merged.get("source_language") or "").strip()
    merged["target_language"] = str(merged.get("target_language") or "").strip()
    merged["ocr"] = str(merged.get("ocr") or "").strip()
    translator = str(merged.get("translator") or "").strip()
    merged["translator"] = _TRANSLATOR_ALIASES.get(translator, translator)
    merged["workflow_mode"] = str(merged.get("workflow_mode") or "").strip()
    merged["use_gpu"] = bool(merged.get("use_gpu", True))
    merged["export_settings"] = (
        dict(merged.get("export_settings") or {})
        if isinstance(merged.get("export_settings"), dict)
        else {}
    )
    merged["render_settings"] = (
        dict(merged.get("render_settings") or {})
        if isinstance(merged.get("render_settings"), dict)
        else {}
    )
    return merged


def merge_series_global_settings(
    current: dict[str, object] | None,
    updates: dict[str, object] | None,
) -> dict[str, object]:
    merged = normalize_series_global_settings(current)
    if isinstance(updates, dict):
        merged.update(updates)
    return normalize_series_global_settings(merged)


def scan_series_source_files(root_dir: str) -> list[str]:
    root_dir = os.path.normpath(os.path.abspath(root_dir or ""))
    if not root_dir or not os.path.isdir(root_dir):
        return []

    results: list[str] = []
    pending = [root_dir]
    while pending:
        current_dir = pending.pop()
        try:
            with os.scandir(current_dir) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            pending.append(entry.path)
                            continue
                        if not entry.is_file(follow_symlinks=False):
                            continue
                    except OSError:
                        continue

                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext == SERIES_PROJECT_FILE_EXT:
                        continue
                    if ext in SUPPORTED_SERIES_SOURCE_EXTS:
                        results.append(os.path.normpath(os.path.abspath(entry.path)))
        except OSError:
            continue

    results.sort(key=lambda path: path.lower())
    return results


def normalized_series_source_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(path or "")))


def filter_series_candidate_paths(
    existing_source_paths: Iterable[str],
    candidate_paths: Iterable[str],
) -> dict[str, list[str]]:
    existing = {
        normalized_series_source_path(path)
        for path in existing_source_paths
        if str(path or "").strip()
    }
    seen_new: set[str] = set()
    accepted: list[str] = []
    skipped_existing: list[str] = []
    skipped_duplicates: list[str] = []

    for path in candidate_paths:
        clean_path = os.path.normpath(os.path.abspath(path or ""))
        normalized = normalized_series_source_path(clean_path)
        if not normalized:
            continue
        if normalized in existing:
            skipped_existing.append(clean_path)
            continue
        if normalized in seen_new:
            skipped_duplicates.append(clean_path)
            continue
        seen_new.add(normalized)
        accepted.append(clean_path)

    return {
        "accepted": accepted,
        "skipped_existing": skipped_existing,
        "skipped_duplicates": skipped_duplicates,
    }


def relative_series_source_path(root_dir: str, path: str) -> str:
    root = os.path.normpath(os.path.abspath(root_dir or ""))
    target = os.path.normpath(os.path.abspath(path or ""))
    if not root or not target:
        return os.path.basename(target or "")
    try:
        return os.path.relpath(target, root)
    except ValueError:
        return os.path.basename(target)


def _ordered_items(items: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    return sorted(
        [dict(item) for item in items],
        key=lambda item: int(item.get("queue_index", 0) or 0),
    )


def ordered_series_item_ids(items: Iterable[dict[str, object]]) -> list[str]:
    return [
        str(item.get("series_item_id") or "")
        for item in _ordered_items(items)
        if str(item.get("series_item_id") or "").strip()
    ]


def pending_series_item_ids(items: Iterable[dict[str, object]]) -> list[str]:
    return [
        str(item.get("series_item_id") or "")
        for item in _ordered_items(items)
        if str(item.get("series_item_id") or "").strip()
        and str(item.get("status") or SERIES_QUEUE_STATUS_PENDING).strip().lower()
        == SERIES_QUEUE_STATUS_PENDING
    ]


@dataclass
class _StubSettingsPage:
    source_lang: str
    target_lang: str
    extra_context: str = ""

    def get_llm_settings(self) -> dict[str, str]:
        return {"extra_context": self.extra_context}


@dataclass
class _StubImageViewer:
    webtoon_view_state: dict


@dataclass
class _StubBatchReportController:
    def export_latest_report_for_project(self) -> None:
        return None


class _StubSeriesChildContext:
    def __init__(
        self,
        image_files: list[str],
        source_lang: str,
        target_lang: str,
        temp_dir: str,
    ) -> None:
        self.image_files = list(image_files)
        self.curr_img_idx = 0 if self.image_files else -1
        self.image_states = {}
        self.image_data = {}
        self.image_history = {}
        self.in_memory_history = {}
        self.current_history_index = {}
        self.displayed_images = set()
        self.loaded_images = []
        self.image_patches = {}
        self.export_source_by_path = {}
        self.project_file = None
        self.temp_dir = temp_dir
        self.webtoon_mode = False
        self.project_output_preferences = default_project_output_preferences()
        self.settings_page = _StubSettingsPage(source_lang=source_lang, target_lang=target_lang)
        self.image_viewer = _StubImageViewer(webtoon_view_state={})
        self.batch_report_ctrl = _StubBatchReportController()

        for file_path in self.image_files:
            self.image_history[file_path] = [file_path]
            self.current_history_index[file_path] = 0
            self.image_states[file_path] = {
                "viewer_state": {},
                "source_lang": source_lang,
                "target_lang": target_lang,
                "brush_strokes": [],
                "blk_list": [],
                "skip": False,
                "export_group_name": os.path.splitext(os.path.basename(file_path))[0],
            }


def _load_embedded_projects(file_name: str) -> dict[str, dict[str, object]]:
    conn = sqlite3.connect(file_name, timeout=30.0)
    try:
        projects = {}
        for project_hash, display_name, project_size, project_blob in conn.execute(
            """
            SELECT project_hash, display_name, project_size, project_blob
            FROM embedded_projects
            """
        ):
            projects[str(project_hash)] = {
                "project_hash": str(project_hash),
                "display_name": str(display_name),
                "project_size": int(project_size),
                "project_blob": bytes(project_blob),
            }
        return projects
    finally:
        conn.close()


def _update_series_snapshot_metadata(
    file_name: str,
    *,
    manifest: dict[str, object] | None = None,
    items: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    conn = sqlite3.connect(file_name, timeout=30.0)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            manifest_row = conn.execute(
                "SELECT manifest_blob FROM series_manifest WHERE id = 1"
            ).fetchone()
            if manifest_row is None:
                raise ValueError("Invalid .seriesctpr: missing manifest")
            next_manifest = msgpack.unpackb(manifest_row[0], raw=False)
            if manifest is not None:
                next_manifest.update(dict(manifest))
            next_manifest["updated_at"] = _now_iso()
            next_manifest["series_settings"] = normalize_series_settings(
                next_manifest.get("series_settings")
                if isinstance(next_manifest.get("series_settings"), dict)
                else None
            )
            next_manifest["global_settings"] = normalize_series_global_settings(
                next_manifest.get("global_settings")
                if isinstance(next_manifest.get("global_settings"), dict)
                else None
            )
            next_manifest["series_queue_runtime"] = normalize_series_queue_runtime(
                next_manifest.get("series_queue_runtime")
                if isinstance(next_manifest.get("series_queue_runtime"), dict)
                else None
            )
            conn.execute(
                "INSERT OR REPLACE INTO series_manifest(id, manifest_blob) VALUES(1, ?)",
                (sqlite3.Binary(msgpack.packb(next_manifest, use_bin_type=True)),),
            )
            if items is not None:
                next_items = [dict(item) for item in items]
                item_ids = {str(item["series_item_id"]) for item in next_items}
                existing_ids = [
                    str(row[0])
                    for row in conn.execute("SELECT series_item_id FROM series_items")
                ]
                for item_id in existing_ids:
                    if item_id not in item_ids:
                        conn.execute(
                            "DELETE FROM series_items WHERE series_item_id = ?",
                            (item_id,),
                        )
                for item in next_items:
                    conn.execute(
                        "INSERT OR REPLACE INTO series_items(series_item_id, item_blob) VALUES(?, ?)",
                        (
                            str(item["series_item_id"]),
                            sqlite3.Binary(msgpack.packb(item, use_bin_type=True)),
                        ),
                    )
                referenced_hashes = {
                    str(item.get("embedded_project_blob_hash") or "").strip()
                    for item in next_items
                    if str(item.get("embedded_project_blob_hash") or "").strip()
                }
                project_hashes = [
                    str(row[0])
                    for row in conn.execute("SELECT project_hash FROM embedded_projects")
                ]
                for project_hash in project_hashes:
                    if project_hash not in referenced_hashes:
                        conn.execute(
                            "DELETE FROM embedded_projects WHERE project_hash = ?",
                            (project_hash,),
                        )
            return next_manifest
    finally:
        conn.close()


def _write_series_snapshot(
    file_name: str,
    *,
    manifest: dict[str, object],
    items: list[dict[str, object]],
    embedded_projects: dict[str, dict[str, object]],
) -> None:
    target_dir = os.path.dirname(os.path.abspath(file_name))
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    referenced_hashes = {
        str(item.get("embedded_project_blob_hash") or "").strip()
        for item in items
        if str(item.get("embedded_project_blob_hash") or "").strip()
    }
    filtered_projects = {
        project_hash: project
        for project_hash, project in embedded_projects.items()
        if project_hash in referenced_hashes
    }

    fd, temp_db_path = tempfile.mkstemp(
        prefix=".seriesctpr_tmp_",
        suffix=SERIES_PROJECT_FILE_EXT,
        dir=target_dir or None,
    )
    os.close(fd)
    conn = sqlite3.connect(temp_db_path, check_same_thread=False, timeout=30.0)
    _configure_connection(conn)
    _init_schema(conn)
    try:
        with conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                ("series_project_format_version", str(SERIES_PROJECT_FORMAT_VERSION)),
            )
            conn.execute(
                "INSERT OR REPLACE INTO series_manifest(id, manifest_blob) VALUES(1, ?)",
                (sqlite3.Binary(msgpack.packb(manifest, use_bin_type=True)),),
            )
            for item in items:
                conn.execute(
                    "INSERT OR REPLACE INTO series_items(series_item_id, item_blob) VALUES(?, ?)",
                    (
                        str(item["series_item_id"]),
                        sqlite3.Binary(msgpack.packb(item, use_bin_type=True)),
                    ),
                )
            for project in filtered_projects.values():
                conn.execute(
                    """
                    INSERT OR REPLACE INTO embedded_projects(project_hash, display_name, project_size, project_blob)
                    VALUES(?, ?, ?, ?)
                    """,
                    (
                        str(project["project_hash"]),
                        str(project["display_name"]),
                        int(project["project_size"]),
                        sqlite3.Binary(project["project_blob"]),
                    ),
                )
        conn.close()
        os.replace(temp_db_path, file_name)
    finally:
        try:
            conn.close()
        except Exception:
            pass
        if os.path.exists(temp_db_path):
            try:
                os.remove(temp_db_path)
            except OSError:
                pass


def _create_child_project_blob_from_source(
    source_path: str,
    *,
    source_lang: str,
    target_lang: str,
    pdf_import_format: str,
) -> tuple[bytes, dict[str, object]]:
    source_path = os.path.normpath(os.path.abspath(source_path))
    temp_root = tempfile.mkdtemp(prefix="series_child_")
    child_project_path = os.path.join(
        temp_root,
        f"{os.path.splitext(os.path.basename(source_path))[0]}{PROJECT_FILE_EXT}",
    )
    file_handler = FileHandler()
    prepared = file_handler.prepare_files(
        [source_path],
        extend=False,
        import_format=pdf_import_format,
    )
    try:
        stub = _StubSeriesChildContext(
            image_files=prepared,
            source_lang=source_lang,
            target_lang=target_lang,
            temp_dir=tempfile.mkdtemp(prefix="series_child_project_", dir=temp_root),
        )
        save_state_to_proj_file(stub, child_project_path)
        payload = _read_file_bytes(child_project_path)
        source_records = {}
        for prepared_path in prepared:
            lazy_source = get_prepared_path_source(prepared_path)
            archive_path = str((lazy_source or {}).get("archive_path", "")).strip()
            if archive_path:
                source_records[prepared_path] = {
                    "kind": "archive",
                    "source_path": os.path.abspath(archive_path),
                }
            else:
                source_records[prepared_path] = {
                    "kind": "file",
                    "source_path": os.path.abspath(prepared_path),
                }
        return payload, {
            "page_count": len(prepared),
            "source_records": source_records,
        }
    finally:
        close_state_store(child_project_path)
        for archive in list(file_handler.archive_info):
            archive_temp = archive.get("temp_dir")
            if archive_temp and os.path.isdir(archive_temp):
                shutil.rmtree(archive_temp, ignore_errors=True)
        shutil.rmtree(temp_root, ignore_errors=True)


def build_series_item_from_path(
    source_path: str,
    *,
    root_dir: str,
    queue_index: int,
    source_lang: str,
    target_lang: str,
    pdf_import_format: str = "png",
) -> tuple[dict[str, object], dict[str, object]]:
    source_path = os.path.normpath(os.path.abspath(source_path))
    display_name = os.path.basename(source_path)
    source_kind = SERIES_SOURCE_KIND_CTPR if is_single_project_file(source_path) else SERIES_SOURCE_KIND_FILE

    if source_kind == SERIES_SOURCE_KIND_CTPR:
        payload = _read_file_bytes(source_path)
        child_meta = {"page_count": None}
    else:
        payload, child_meta = _create_child_project_blob_from_source(
            source_path,
            source_lang=source_lang,
            target_lang=target_lang,
            pdf_import_format=pdf_import_format,
        )

    blob_hash = _sha256_bytes(payload)
    item = {
        "series_item_id": str(uuid.uuid4()),
        "queue_index": int(queue_index),
        "display_name": display_name,
        "source_kind": source_kind,
        "source_origin_path": source_path,
        "source_origin_relpath": relative_series_source_path(root_dir, source_path),
        "imported_at": _now_iso(),
        "updated_at": _now_iso(),
        "status": SERIES_QUEUE_STATUS_PENDING,
        "embedded_project_blob_hash": blob_hash,
        "child_page_count": child_meta.get("page_count"),
    }
    project_entry = {
        "project_hash": blob_hash,
        "display_name": display_name,
        "project_size": len(payload),
        "project_blob": payload,
    }
    return item, project_entry


def create_series_project(
    file_name: str,
    *,
    root_dir: str,
    items: list[dict[str, object]],
    embedded_projects: list[dict[str, object]],
    series_settings: dict[str, object] | None = None,
    global_settings: dict[str, object] | None = None,
) -> None:
    root_dir = os.path.normpath(os.path.abspath(root_dir or ""))
    manifest = {
        "series_project_type": PROJECT_KIND_SERIES,
        "series_project_format_version": SERIES_PROJECT_FORMAT_VERSION,
        "root_dir": root_dir,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "series_settings": normalize_series_settings(series_settings),
        "global_settings": normalize_series_global_settings(global_settings),
        "series_navigation_history": {"back": [], "forward": []},
        "series_queue_runtime": normalize_series_queue_runtime(None),
    }
    project_map = {
        str(project["project_hash"]): dict(project)
        for project in embedded_projects
    }
    _write_series_snapshot(
        file_name,
        manifest=manifest,
        items=list(items),
        embedded_projects=project_map,
    )


def load_series_project(file_name: str) -> dict[str, object]:
    conn = sqlite3.connect(file_name, timeout=30.0)
    try:
        manifest_row = conn.execute("SELECT manifest_blob FROM series_manifest WHERE id = 1").fetchone()
        if manifest_row is None or manifest_row[0] is None:
            raise ValueError("Invalid .seriesctpr: missing manifest")
        manifest = msgpack.unpackb(manifest_row[0], raw=False)
        manifest["series_settings"] = normalize_series_settings(
            manifest.get("series_settings")
            if isinstance(manifest.get("series_settings"), dict)
            else None
        )
        manifest["global_settings"] = normalize_series_global_settings(
            manifest.get("global_settings")
            if isinstance(manifest.get("global_settings"), dict)
            else None
        )
        manifest["series_queue_runtime"] = normalize_series_queue_runtime(
            manifest.get("series_queue_runtime")
            if isinstance(manifest.get("series_queue_runtime"), dict)
            else None
        )
        items = [
            msgpack.unpackb(row[0], raw=False)
            for row in conn.execute("SELECT item_blob FROM series_items")
        ]
        items.sort(key=lambda item: int(item.get("queue_index", 0)))
        return {
            "manifest": manifest,
            "items": items,
        }
    finally:
        conn.close()


def load_series_project_blob(file_name: str, project_hash: str) -> bytes:
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(file_name, timeout=30.0)
        row = conn.execute(
            "SELECT project_blob FROM embedded_projects WHERE project_hash = ?",
            (project_hash,),
        ).fetchone()
        if row is None or row[0] is None:
            raise KeyError(project_hash)
        return bytes(row[0])
    finally:
        if conn is not None:
            conn.close()


def materialize_series_child_project(
    file_name: str,
    item: dict[str, object],
    *,
    temp_dir: str | None = None,
) -> str:
    blob_hash = str(item.get("embedded_project_blob_hash") or "")
    if not blob_hash:
        raise ValueError("Series item is missing embedded project hash")
    work_dir = temp_dir or tempfile.mkdtemp(prefix="series_child_materialized_")
    os.makedirs(work_dir, exist_ok=True)
    target_path = os.path.join(
        work_dir,
        f"{os.path.splitext(str(item.get('display_name') or item.get('series_item_id') or 'child'))[0]}{PROJECT_FILE_EXT}",
    )
    fd, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(target_path)}.",
        suffix=".partial",
        dir=work_dir,
    )
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(file_name, timeout=30.0)
        row = conn.execute(
            "SELECT rowid, project_size FROM embedded_projects WHERE project_hash = ?",
            (blob_hash,),
        ).fetchone()
        if row is None:
            raise KeyError(blob_hash)
        digest = hashlib.sha256()
        copied = 0
        with os.fdopen(fd, "wb") as output, conn.blobopen(
            "embedded_projects",
            "project_blob",
            int(row[0]),
            readonly=True,
        ) as blob:
            for chunk in iter(lambda: blob.read(1024 * 1024), b""):
                output.write(chunk)
                digest.update(chunk)
                copied += len(chunk)
            output.flush()
            os.fsync(output.fileno())
        if copied != int(row[1]) or digest.hexdigest() != blob_hash:
            raise ValueError("Embedded child project failed integrity verification")
        os.replace(temporary_path, target_path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            os.remove(temporary_path)
        except OSError:
            pass
        raise
    finally:
        if conn is not None:
            conn.close()
    return target_path


def save_series_manifest(
    file_name: str,
    *,
    manifest: dict[str, object] | None = None,
    items: list[dict[str, object]] | None = None,
    embedded_projects: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    if embedded_projects is None:
        return _update_series_snapshot_metadata(
            file_name,
            manifest=manifest,
            items=items,
        )
    state = load_series_project(file_name)
    next_manifest = dict(state["manifest"])
    if manifest is not None:
        next_manifest.update(dict(manifest))
    next_manifest["updated_at"] = _now_iso()
    next_items = list(items) if items is not None else list(state["items"])
    _write_series_snapshot(
        file_name,
        manifest=next_manifest,
        items=next_items,
        embedded_projects=embedded_projects,
    )
    return next_manifest


def build_series_run_summary(
    *,
    done_count: int,
    failed_count: int,
    skipped_count: int,
    started_at: str | None,
    finished_at: str | None,
) -> dict[str, object]:
    duration_sec = None
    try:
        if started_at and finished_at:
            started = datetime.fromisoformat(str(started_at))
            finished = datetime.fromisoformat(str(finished_at))
            duration_sec = max(0, int((finished - started).total_seconds()))
    except ValueError:
        duration_sec = None
    return normalize_series_run_summary(
        {
            "done_count": done_count,
            "failed_count": failed_count,
            "skipped_count": skipped_count,
            "duration_sec": duration_sec,
            "started_at": started_at,
            "finished_at": finished_at,
        }
    )


def normalize_series_recovery_state(
    manifest: dict[str, object],
    items: list[dict[str, object]],
) -> tuple[dict[str, object], list[dict[str, object]], bool]:
    next_manifest = dict(manifest)
    next_items = [dict(item) for item in items]
    queue_runtime = normalize_series_queue_runtime(next_manifest.get("series_queue_runtime"))
    item_by_id = {
        str(item.get("series_item_id") or ""): item
        for item in next_items
        if str(item.get("series_item_id") or "").strip()
    }
    running_item_ids = [
        item_id
        for item_id, item in item_by_id.items()
        if str(item.get("status") or "").strip().lower() == SERIES_QUEUE_STATUS_RUNNING
    ]
    changed = False
    active_item_id = str(queue_runtime.get("active_item_id") or "").strip() or None
    if active_item_id:
        active_item = item_by_id.get(active_item_id)
        if active_item is None or str(active_item.get("status") or "").lower() not in {
            SERIES_QUEUE_STATUS_PENDING,
            SERIES_QUEUE_STATUS_RUNNING,
        }:
            active_item_id = None
            changed = True
    should_pause = bool(
        queue_runtime.get("queue_state") == SERIES_QUEUE_STATE_RUNNING
        or active_item_id
        or running_item_ids
    )

    if should_pause:
        for item_id in running_item_ids:
            item = item_by_id[item_id]
            item["status"] = SERIES_QUEUE_STATUS_PENDING
            item["updated_at"] = _now_iso()
            changed = True

        if not active_item_id and running_item_ids:
            active_item_id = running_item_ids[0]
            changed = True

        pending_ids = [
            item_id
            for item_id in list(queue_runtime.get("pending_item_ids") or [])
            if item_id in item_by_id
        ]
        if active_item_id and active_item_id in item_by_id:
            pending_ids = [item_id for item_id in pending_ids if item_id != active_item_id]
            pending_ids.insert(0, active_item_id)

        for item_id in pending_series_item_ids(next_items):
            if item_id not in pending_ids:
                pending_ids.append(item_id)

        queue_runtime["queue_state"] = SERIES_QUEUE_STATE_PAUSED
        queue_runtime["pause_requested"] = False
        queue_runtime["pending_item_ids"] = pending_ids
        queue_runtime["active_item_id"] = active_item_id
        changed = True

    next_manifest["series_queue_runtime"] = normalize_series_queue_runtime(queue_runtime)
    return next_manifest, next_items, changed


def add_series_paths(
    file_name: str,
    *,
    root_dir: str,
    paths: list[str],
    source_lang: str,
    target_lang: str,
    pdf_import_format: str = "png",
) -> list[dict[str, object]]:
    state = load_series_project(file_name)
    items = list(state["items"])
    project_map = _load_embedded_projects(file_name)
    start_index = len(items) + 1
    appended_items: list[dict[str, object]] = []
    for offset, path in enumerate(paths):
        item, project_entry = build_series_item_from_path(
            path,
            root_dir=root_dir,
            queue_index=start_index + offset,
            source_lang=source_lang,
            target_lang=target_lang,
            pdf_import_format=pdf_import_format,
        )
        items.append(item)
        project_map[str(project_entry["project_hash"])] = project_entry
        appended_items.append(item)
    manifest = dict(state["manifest"])
    manifest["updated_at"] = _now_iso()
    _write_series_snapshot(
        file_name,
        manifest=manifest,
        items=items,
        embedded_projects=project_map,
    )
    return items


def update_series_child_from_file(
    file_name: str,
    *,
    series_item_id: str,
    child_project_path: str,
) -> dict[str, object]:
    with open(child_project_path, "rb") as source:
        new_hash, project_size = _hash_stream(source)
        source.seek(0)
        conn = sqlite3.connect(file_name, timeout=30.0)
        try:
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                item_row = conn.execute(
                    "SELECT item_blob FROM series_items WHERE series_item_id = ?",
                    (str(series_item_id),),
                ).fetchone()
                if item_row is None:
                    raise KeyError(series_item_id)
                target_item = msgpack.unpackb(item_row[0], raw=False)
                existing = conn.execute(
                    "SELECT rowid, project_size FROM embedded_projects WHERE project_hash = ?",
                    (new_hash,),
                ).fetchone()
                if existing is None:
                    conn.execute(
                        "INSERT INTO embedded_projects(project_hash, display_name, project_size, project_blob) VALUES(?, ?, ?, zeroblob(?))",
                        (
                            new_hash,
                            str(target_item.get("display_name") or os.path.basename(child_project_path)),
                            project_size,
                            project_size,
                        ),
                    )
                    rowid = conn.execute(
                        "SELECT rowid FROM embedded_projects WHERE project_hash = ?",
                        (new_hash,),
                    ).fetchone()[0]
                    with conn.blobopen(
                        "embedded_projects",
                        "project_blob",
                        int(rowid),
                        readonly=False,
                    ) as blob:
                        while chunk := source.read(1024 * 1024):
                            blob.write(chunk)
                elif int(existing[1]) != project_size:
                    raise ValueError("Existing embedded child project size does not match its hash")
                else:
                    digest = hashlib.sha256()
                    copied = 0
                    with conn.blobopen(
                        "embedded_projects",
                        "project_blob",
                        int(existing[0]),
                        readonly=True,
                    ) as blob:
                        for chunk in iter(lambda: blob.read(1024 * 1024), b""):
                            digest.update(chunk)
                            copied += len(chunk)
                    if copied != project_size or digest.hexdigest() != new_hash:
                        raise ValueError("Existing embedded child project failed integrity verification")

                target_item["embedded_project_blob_hash"] = new_hash
                target_item["updated_at"] = _now_iso()
                conn.execute(
                    "UPDATE series_items SET item_blob = ? WHERE series_item_id = ?",
                    (
                        sqlite3.Binary(msgpack.packb(target_item, use_bin_type=True)),
                        str(series_item_id),
                    ),
                )
                manifest_row = conn.execute(
                    "SELECT manifest_blob FROM series_manifest WHERE id = 1"
                ).fetchone()
                if manifest_row is None:
                    raise ValueError("Invalid .seriesctpr: missing manifest")
                manifest = msgpack.unpackb(manifest_row[0], raw=False)
                manifest["updated_at"] = _now_iso()
                conn.execute(
                    "UPDATE series_manifest SET manifest_blob = ? WHERE id = 1",
                    (sqlite3.Binary(msgpack.packb(manifest, use_bin_type=True)),),
                )
                referenced_hashes = {
                    str(item.get("embedded_project_blob_hash") or "").strip()
                    for (item_blob,) in conn.execute(
                        "SELECT item_blob FROM series_items"
                    )
                    for item in [msgpack.unpackb(item_blob, raw=False)]
                    if str(item.get("embedded_project_blob_hash") or "").strip()
                }
                for (project_hash,) in list(
                    conn.execute("SELECT project_hash FROM embedded_projects")
                ):
                    if str(project_hash) not in referenced_hashes:
                        conn.execute(
                            "DELETE FROM embedded_projects WHERE project_hash = ?",
                            (str(project_hash),),
                        )
            return target_item
        finally:
            conn.close()


def update_series_queue_runtime(
    file_name: str,
    *,
    queue_state: str | object = _UNSET,
    pause_requested: bool | object = _UNSET,
    pending_item_ids: Iterable[str] | object = _UNSET,
    active_item_id: str | None | object = _UNSET,
    failed_item_ids: Iterable[str] | object = _UNSET,
    skipped_item_ids: Iterable[str] | object = _UNSET,
    failed_item_id: str | None | object = _UNSET,
    completed_item_ids: Iterable[str] | object = _UNSET,
    retry_remaining_by_item: dict[str, int] | object = _UNSET,
    last_run_started_at: str | None | object = _UNSET,
    last_run_finished_at: str | None | object = _UNSET,
    last_run_summary: dict[str, object] | object = _UNSET,
) -> dict[str, object]:
    conn = sqlite3.connect(file_name, timeout=30.0)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT manifest_blob FROM series_manifest WHERE id = 1"
            ).fetchone()
            if row is None:
                raise ValueError("Invalid .seriesctpr: missing manifest")
            manifest = msgpack.unpackb(row[0], raw=False)
            queue_runtime = normalize_series_queue_runtime(
                manifest.get("series_queue_runtime")
            )
            if queue_state is not _UNSET:
                queue_runtime["queue_state"] = queue_state
            if pause_requested is not _UNSET:
                queue_runtime["pause_requested"] = bool(pause_requested)
            if pending_item_ids is not _UNSET:
                queue_runtime["pending_item_ids"] = list(pending_item_ids or [])
            if active_item_id is not _UNSET:
                queue_runtime["active_item_id"] = active_item_id
            if failed_item_ids is not _UNSET:
                queue_runtime["failed_item_ids"] = list(failed_item_ids or [])
            if skipped_item_ids is not _UNSET:
                queue_runtime["skipped_item_ids"] = list(skipped_item_ids or [])
            if failed_item_id is not _UNSET:
                queue_runtime["failed_item_id"] = failed_item_id
            if completed_item_ids is not _UNSET:
                queue_runtime["completed_item_ids"] = list(completed_item_ids or [])
            if retry_remaining_by_item is not _UNSET:
                queue_runtime["retry_remaining_by_item"] = dict(retry_remaining_by_item or {})
            if last_run_started_at is not _UNSET:
                queue_runtime["last_run_started_at"] = last_run_started_at
            if last_run_finished_at is not _UNSET:
                queue_runtime["last_run_finished_at"] = last_run_finished_at
            if last_run_summary is not _UNSET:
                queue_runtime["last_run_summary"] = (
                    normalize_series_run_summary(last_run_summary)
                    if isinstance(last_run_summary, dict)
                    else default_series_run_summary()
                )
            manifest["series_queue_runtime"] = normalize_series_queue_runtime(queue_runtime)
            manifest["updated_at"] = _now_iso()
            conn.execute(
                "UPDATE series_manifest SET manifest_blob = ? WHERE id = 1",
                (sqlite3.Binary(msgpack.packb(manifest, use_bin_type=True)),),
            )
        return manifest
    finally:
        conn.close()


def update_series_navigation_history(
    file_name: str,
    *,
    back: list[dict[str, object]],
    forward: list[dict[str, object]],
) -> dict[str, object]:
    return save_series_manifest(
        file_name,
        manifest={
            "series_navigation_history": {
                "back": list(back),
                "forward": list(forward),
            }
        },
    )


def update_series_global_settings(
    file_name: str,
    global_settings: dict[str, object],
) -> dict[str, object]:
    return update_series_settings(file_name, global_settings=global_settings)


def update_series_settings(
    file_name: str,
    series_settings: dict[str, object] | None = None,
    *,
    global_settings: dict[str, object] | None = None,
) -> dict[str, object]:
    conn = sqlite3.connect(file_name, timeout=30.0)
    try:
        with conn:
            # 설정끼리 겹쳐도 최신 매니페스트를 기준으로 합친다.
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT manifest_blob FROM series_manifest WHERE id = 1"
            ).fetchone()
            if row is None or row[0] is None:
                raise ValueError("Invalid .seriesctpr: missing manifest")
            manifest = msgpack.unpackb(row[0], raw=False)
            previous = dict(manifest)
            if series_settings is not None:
                manifest["series_settings"] = normalize_series_settings(series_settings)
            if global_settings is not None:
                manifest["global_settings"] = merge_series_global_settings(
                    manifest.get("global_settings"), global_settings
                )
            if manifest != previous:
                manifest["updated_at"] = _now_iso()
                conn.execute(
                    "UPDATE series_manifest SET manifest_blob = ? WHERE id = 1",
                    (msgpack.packb(manifest, use_bin_type=True),),
                )
        return manifest
    finally:
        conn.close()


def update_series_item_status(
    file_name: str,
    *,
    series_item_id: str,
    status: str,
) -> list[dict[str, object]]:
    conn = sqlite3.connect(file_name, timeout=30.0)
    try:
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT item_blob FROM series_items WHERE series_item_id = ?",
                (str(series_item_id),),
            ).fetchone()
            if row is None:
                raise KeyError(series_item_id)
            item = msgpack.unpackb(row[0], raw=False)
            item["status"] = str(status)
            item["updated_at"] = _now_iso()
            conn.execute(
                "UPDATE series_items SET item_blob = ? WHERE series_item_id = ?",
                (
                    sqlite3.Binary(msgpack.packb(item, use_bin_type=True)),
                    str(series_item_id),
                ),
            )
            manifest_row = conn.execute(
                "SELECT manifest_blob FROM series_manifest WHERE id = 1"
            ).fetchone()
            if manifest_row is None:
                raise ValueError("Invalid .seriesctpr: missing manifest")
            manifest = msgpack.unpackb(manifest_row[0], raw=False)
            manifest["updated_at"] = _now_iso()
            conn.execute(
                "UPDATE series_manifest SET manifest_blob = ? WHERE id = 1",
                (sqlite3.Binary(msgpack.packb(manifest, use_bin_type=True)),),
            )
            items = [
                msgpack.unpackb(item_row[0], raw=False)
                for item_row in conn.execute("SELECT item_blob FROM series_items")
            ]
            items.sort(key=lambda current: int(current.get("queue_index", 0)))
        return items
    finally:
        conn.close()


def update_series_item_manual_status(
    file_name: str,
    *,
    series_item_id: str,
    status: str,
) -> dict[str, object]:
    target_status = str(status or "").strip().lower()
    if target_status not in {SERIES_QUEUE_STATUS_PENDING, SERIES_QUEUE_STATUS_DONE}:
        raise ValueError(f"Unsupported manual series status: {status}")

    state = load_series_project(file_name)
    manifest = dict(state["manifest"])
    items = [dict(item) for item in state["items"]]
    target_id = str(series_item_id or "").strip()
    if not target_id:
        raise KeyError(series_item_id)

    target_item = None
    for item in items:
        if str(item.get("series_item_id") or "") == target_id:
            target_item = item
            break
    if target_item is None:
        raise KeyError(series_item_id)

    target_item["status"] = target_status
    target_item["updated_at"] = _now_iso()

    ordered_items = _ordered_items(items)
    pending_ids = [
        str(item.get("series_item_id") or "")
        for item in ordered_items
        if str(item.get("series_item_id") or "").strip()
        and str(item.get("status") or "").strip().lower() == SERIES_QUEUE_STATUS_PENDING
    ]
    completed_ids = [
        str(item.get("series_item_id") or "")
        for item in ordered_items
        if str(item.get("series_item_id") or "").strip()
        and str(item.get("status") or "").strip().lower() == SERIES_QUEUE_STATUS_DONE
    ]

    item_ids = {
        str(item.get("series_item_id") or "")
        for item in ordered_items
        if str(item.get("series_item_id") or "").strip()
    }
    queue_runtime = normalize_series_queue_runtime(manifest.get("series_queue_runtime"))
    failed_ids = [
        str(item_id)
        for item_id in list(queue_runtime.get("failed_item_ids") or [])
        if str(item_id) in item_ids and str(item_id) != target_id
    ]
    skipped_ids = [
        str(item_id)
        for item_id in list(queue_runtime.get("skipped_item_ids") or [])
        if str(item_id) in item_ids and str(item_id) != target_id
    ]
    retry_remaining = {
        str(item_id): int(remaining)
        for item_id, remaining in dict(queue_runtime.get("retry_remaining_by_item") or {}).items()
        if str(item_id) in item_ids and str(item_id) != target_id
    }
    active_item_id = str(queue_runtime.get("active_item_id") or "").strip() or None
    failed_item_id = str(queue_runtime.get("failed_item_id") or "").strip() or None
    if active_item_id == target_id:
        active_item_id = None
    if failed_item_id == target_id:
        failed_item_id = None

    queue_state = str(queue_runtime.get("queue_state") or SERIES_QUEUE_STATE_IDLE)
    if queue_state == SERIES_QUEUE_STATE_PAUSED and not pending_ids:
        queue_state = SERIES_QUEUE_STATE_IDLE
    elif queue_state == SERIES_QUEUE_STATE_RUNNING and active_item_id is None:
        queue_state = SERIES_QUEUE_STATE_PAUSED if pending_ids else SERIES_QUEUE_STATE_IDLE

    queue_runtime.update(
        {
            "queue_state": queue_state,
            "pause_requested": False,
            "pending_item_ids": pending_ids,
            "active_item_id": active_item_id,
            "completed_item_ids": completed_ids,
            "failed_item_ids": failed_ids,
            "skipped_item_ids": skipped_ids,
            "failed_item_id": failed_item_id,
            "retry_remaining_by_item": retry_remaining,
        }
    )
    manifest["series_queue_runtime"] = normalize_series_queue_runtime(queue_runtime)
    manifest = save_series_manifest(
        file_name,
        manifest={"series_queue_runtime": manifest["series_queue_runtime"]},
        items=items,
    )
    return {
        "manifest": manifest,
        "items": items,
    }


def update_series_items_order(
    file_name: str,
    ordered_item_ids: list[str],
) -> list[dict[str, object]]:
    state = load_series_project(file_name)
    items_by_id = {
        str(item["series_item_id"]): dict(item)
        for item in state["items"]
    }
    ordered_items: list[dict[str, object]] = []
    seen_ids: set[str] = set()

    for index, item_id in enumerate(ordered_item_ids, start=1):
        item = items_by_id.get(str(item_id))
        if item is None:
            continue
        seen_ids.add(str(item_id))
        item["queue_index"] = index
        item["updated_at"] = _now_iso()
        ordered_items.append(item)

    for item_id, item in items_by_id.items():
        if item_id in seen_ids:
            continue
        item["queue_index"] = len(ordered_items) + 1
        item["updated_at"] = _now_iso()
        ordered_items.append(item)

    save_series_manifest(file_name, items=ordered_items)
    return ordered_items


def remove_series_item(file_name: str, series_item_id: str) -> list[dict[str, object]]:
    state = load_series_project(file_name)
    items = [
        dict(item)
        for item in state["items"]
        if str(item.get("series_item_id")) != str(series_item_id)
    ]
    for index, item in enumerate(items, start=1):
        item["queue_index"] = index
        item["updated_at"] = _now_iso()
    save_series_manifest(file_name, items=items)
    return items
