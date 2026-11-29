from __future__ import annotations

import hashlib
import os
import sqlite3
import tempfile
import threading
from typing import TYPE_CHECKING

import msgpack

from .checkpoint_store import (
    PROJECT_CHECKPOINT_REFERENCE_KEY,
    ProjectCheckpointReference,
    checkpoint_reference_for_save,
    load_checkpoint_reference_into_project,
)
from .parsers import ProjectDecoder, ProjectEncoder, ensure_string_keys
from modules.utils.automatic_output import (
    default_project_output_preferences,
    normalize_project_output_preferences,
)
from modules.utils.export_paths import normalize_export_source_record, sanitize_export_path_component
from modules.utils.file_handler import ensure_prepared_path_materialized, get_prepared_path_source
from modules.utils.inpaint_strokes import PATCH_KIND_INPAINT, normalize_patch_kind
from modules.utils.project_glossary import normalize_project_glossary

if TYPE_CHECKING:
    from controller import ComicTranslate


_SQLITE_HEADER = b"SQLite format 3\x00"
_CONN_CACHE_LOCK = threading.RLock()
_CONN_CACHE: dict[str, tuple[sqlite3.Connection, threading.RLock]] = {}
_LAZY_BLOB_LOCK = threading.RLock()
_LAZY_BLOBS_BY_PATH: dict[str, tuple[str, str]] = {}


def make_project_load_temp_dir(file_name: str) -> str:
    project_stem = os.path.splitext(os.path.basename(file_name))[0]
    safe_stem = sanitize_export_path_component(project_stem, fallback="project")[:80]
    return tempfile.mkdtemp(prefix=f"tmp_{safe_stem}_")


def is_sqlite_project_file(file_name: str) -> bool:
    if not os.path.isfile(file_name):
        return False
    try:
        with open(file_name, "rb") as fh:
            return fh.read(16) == _SQLITE_HEADER
    except Exception:
        return False


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_file_bytes(path: str) -> bytes:
    with open(path, "rb") as fh:
        return fh.read()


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
        CREATE TABLE IF NOT EXISTS project_manifest (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            manifest_blob BLOB NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS page_state (
            page_path TEXT PRIMARY KEY,
            row_blob BLOB NOT NULL
        )
        """
    )
    # Keep legacy interim table for backward local compatibility.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS project_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            state_blob BLOB NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS blobs (
            hash TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            ext TEXT NOT NULL,
            size INTEGER NOT NULL,
            data BLOB NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS source_fingerprints (
            path TEXT PRIMARY KEY,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            hash TEXT NOT NULL
        )
        """
    )


def _configure_connection(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("PRAGMA temp_store=MEMORY")


def _get_cached_connection(file_name: str) -> tuple[sqlite3.Connection, threading.RLock]:
    db_key = os.path.abspath(file_name)
    with _CONN_CACHE_LOCK:
        cached = _CONN_CACHE.get(db_key)
        if cached is not None:
            return cached

        conn = sqlite3.connect(db_key, check_same_thread=False, timeout=30.0)
        _configure_connection(conn)
        _init_schema(conn)
        lock = threading.RLock()
        _CONN_CACHE[db_key] = (conn, lock)
        return conn, lock


def close_cached_connection(file_name: str | None = None) -> None:
    with _CONN_CACHE_LOCK:
        if file_name:
            db_key = os.path.abspath(file_name)
            cached = _CONN_CACHE.pop(db_key, None)
            if cached is not None:
                conn, _ = cached
                conn.close()
            with _LAZY_BLOB_LOCK:
                stale_paths = [p for p, (mapped_db, _) in _LAZY_BLOBS_BY_PATH.items() if mapped_db == db_key]
                for path in stale_paths:
                    _LAZY_BLOBS_BY_PATH.pop(path, None)
            return

        for conn, _ in _CONN_CACHE.values():
            conn.close()
        _CONN_CACHE.clear()
    with _LAZY_BLOB_LOCK:
        _LAZY_BLOBS_BY_PATH.clear()


def register_lazy_blob_path(project_file: str, output_path: str, blob_hash: str) -> None:
    if not output_path or not blob_hash:
        return
    abs_path = os.path.abspath(output_path)
    db_key = os.path.abspath(project_file)
    # Avoid stale collisions when loading multiple projects into the same temp_dir.
    if os.path.isfile(abs_path):
        try:
            os.remove(abs_path)
        except OSError:
            pass
    with _LAZY_BLOB_LOCK:
        _LAZY_BLOBS_BY_PATH[abs_path] = (db_key, str(blob_hash))


def ensure_lazy_blob_materialized(path: str) -> bool:
    if not path:
        return False
    abs_path = os.path.abspath(path)
    try:
        if os.path.isfile(abs_path) and os.path.getsize(abs_path) > 0:
            return True
    except Exception:
        pass

    with _LAZY_BLOB_LOCK:
        mapped = _LAZY_BLOBS_BY_PATH.get(abs_path)
        if mapped is None:
            return os.path.isfile(abs_path)
        db_key, blob_hash = mapped
        conn, conn_lock = _get_cached_connection(db_key)
        with conn_lock:
            row = conn.execute("SELECT data FROM blobs WHERE hash = ?", (blob_hash,)).fetchone()
        if row is None or row[0] is None:
            return False

        target_dir = os.path.dirname(abs_path)
        if target_dir:
            os.makedirs(target_dir, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=".blob_tmp_", dir=target_dir or None)
        os.close(fd)
        try:
            with open(temp_path, "wb") as fh:
                fh.write(row[0])
            os.replace(temp_path, abs_path)
        finally:
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
    return True


def save_state_to_proj_file_v2(
    comic_translate: "ComicTranslate",
    file_name: str,
    *,
    checkpoint_reference: dict | ProjectCheckpointReference | None = None,
    update_project_reference: bool = True,
    source_project_file: str | None = None,
) -> None:
    """`source_project_file` 은 temp_dir 하위 페이지의 출처로 기록할 프로젝트다.

    비워 두면 종전대로 `comic_translate.project_file` 을 읽는다. 시리즈 자식
    저장처럼 "지금 열려 있는 프로젝트"와 "쓰는 대상"이 다른 경우, 예전에는
    호출자가 `comic_translate.project_file` 을 잠시 바꿔치기했다가 되돌렸다.
    그 전역 조작은 저장을 워커 스레드로 옮기는 순간 메인 스레드와 경합한다.
    """
    saved_project_glossary = normalize_project_glossary(
        getattr(comic_translate, "project_glossary", [])
    )
    normalize_tool_selections = getattr(
        getattr(comic_translate, "settings_page", None),
        "normalize_project_tool_selections",
        None,
    )
    raw_tool_selections = getattr(comic_translate, "project_tool_selections", None)
    if raw_tool_selections is not None and not callable(normalize_tool_selections):
        raise ValueError("Invalid project tool selections.")
    saved_project_tool_selections = (
        normalize_tool_selections(raw_tool_selections)
        if callable(normalize_tool_selections)
        else None
    )
    encoder = ProjectEncoder()
    saved_checkpoint_reference = checkpoint_reference_for_save(
        checkpoint_reference
        if checkpoint_reference is not None
        else getattr(comic_translate, "project_checkpoint_reference", None),
        file_name,
    )

    target_dir = os.path.dirname(os.path.abspath(file_name))
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)

    fd, temp_db_path = tempfile.mkstemp(prefix=".ctprv2_tmp_", suffix=".ctpr", dir=target_dir or None)
    os.close(fd)
    conn = sqlite3.connect(temp_db_path, check_same_thread=False, timeout=30.0)
    _configure_connection(conn)
    _init_schema(conn)
    conn_lock = threading.RLock()

    # Track which hashes have been written in this save so we don't re-read
    # the same file twice, but do NOT hold the payload bytes in memory.
    _written_blob_hashes: set[str] = set()
    fingerprint_updates: dict[str, tuple[int, int, str]] = {}
    image_id_counter = 0
    image_path_to_id: dict[str, int] = {}
    unique_images: dict[int, dict[str, str]] = {}

    image_data_references: dict[str, int] = {}
    image_files_references: dict[str, int] = {}
    in_memory_history_references: dict[str, list[int]] = {}
    image_history_references: dict[str, list[int]] = {}
    image_patches_references: dict[str, list[dict]] = {}

    def add_blob_if_needed(path: str, kind: str) -> str:
        if not ensure_lazy_blob_materialized(path):
            ensure_prepared_path_materialized(path)
        stat = os.stat(path)
        size = int(stat.st_size)
        mtime_ns = int(stat.st_mtime_ns)

        cached = conn.execute(
            """
            SELECT hash FROM source_fingerprints
            WHERE path = ? AND size = ? AND mtime_ns = ?
            """,
            (path, size, mtime_ns),
        ).fetchone()
        if cached and cached[0]:
            blob_hash = str(cached[0])
            blob_exists = conn.execute(
                "SELECT 1 FROM blobs WHERE hash = ? LIMIT 1",
                (blob_hash,),
            ).fetchone()
            if blob_exists:
                return blob_hash

        # Fast path: if this file was materialised from a project blob we
        # already know the content-hash without reading the file.  Verify the
        # blob still exists in the DB and return immediately.
        abs_path = os.path.abspath(path)
        with _LAZY_BLOB_LOCK:
            lazy_mapped = _LAZY_BLOBS_BY_PATH.get(abs_path)
        if lazy_mapped is not None:
            _, lazy_hash = lazy_mapped
            blob_exists = conn.execute(
                "SELECT 1 FROM blobs WHERE hash = ? LIMIT 1",
                (lazy_hash,),
            ).fetchone()
            if blob_exists:
                fingerprint_updates[path] = (size, mtime_ns, lazy_hash)
                _written_blob_hashes.add(lazy_hash)
                return lazy_hash

        payload = _read_file_bytes(path)
        blob_hash = _sha256_bytes(payload)
        if blob_hash not in _written_blob_hashes:
            ext = os.path.splitext(path)[1].lower()
            # Stream directly to DB — avoids holding all payloads in memory.
            conn.execute(
                "INSERT OR IGNORE INTO blobs(hash, kind, ext, size, data) VALUES(?, ?, ?, ?, ?)",
                (blob_hash, kind, ext, len(payload), sqlite3.Binary(payload)),
            )
            _written_blob_hashes.add(blob_hash)
        fingerprint_updates[path] = (size, mtime_ns, blob_hash)
        return blob_hash

    def assign_image_id(path: str) -> int:
        nonlocal image_id_counter
        if path in image_path_to_id:
            return image_path_to_id[path]

        image_id = image_id_counter
        image_id_counter += 1
        image_path_to_id[path] = image_id
        blob_hash = add_blob_if_needed(path, "image")
        unique_images[image_id] = {"hash": blob_hash, "name": os.path.basename(path)}
        return image_id

    for file_path, history in comic_translate.in_memory_history.items():
        in_memory_history_references[file_path] = []
        for idx, _img in enumerate(history):
            path = comic_translate.image_history[file_path][idx]
            image_id = assign_image_id(path)
            if idx == comic_translate.current_history_index.get(file_path, 0):
                image_data_references[file_path] = image_id
            in_memory_history_references[file_path].append(image_id)

    for file_path in comic_translate.image_files:
        image_id = assign_image_id(file_path)
        image_files_references[file_path] = image_id

        if file_path in comic_translate.image_history:
            image_history_references[file_path] = []
            for history_path in comic_translate.image_history[file_path]:
                hist_id = assign_image_id(history_path)
                image_history_references[file_path].append(hist_id)

    for page_path, patch_list in comic_translate.image_patches.items():
        image_patches_references[page_path] = []
        for idx, patch in enumerate(patch_list, start=1):
            src_png = patch["png_path"]
            blob_hash = add_blob_if_needed(src_png, "patch")
            image_patches_references[page_path].append(
                {
                    "bbox": patch["bbox"],
                    "png_hash": blob_hash,
                    "hash": patch["hash"],
                    "kind": normalize_patch_kind(patch.get("kind", PATCH_KIND_INPAINT)),
                    "order": int(patch.get("order", idx) or idx),
                }
            )

    page_paths = list(
        dict.fromkeys(
            list(comic_translate.image_files)
            + list(comic_translate.image_states.keys())
            + list(image_history_references.keys())
            + list(in_memory_history_references.keys())
            + list(image_patches_references.keys())
        )
    )

    page_rows: dict[str, bytes] = {}
    for page_path in page_paths:
        row_payload = {
            "image_state": comic_translate.image_states.get(page_path, {}),
            "image_file_ref": image_files_references.get(page_path),
            "image_data_ref": image_data_references.get(page_path),
            "image_history_refs": image_history_references.get(page_path, []),
            "in_memory_history_refs": in_memory_history_references.get(page_path, []),
            "patches": image_patches_references.get(page_path, []),
        }
        page_rows[page_path] = msgpack.packb(row_payload, default=encoder.encode, use_bin_type=True)

    def resolve_page_export_source(path: str) -> dict[str, str]:
        source_records = getattr(comic_translate, "export_source_by_path", {}) or {}
        source_record = normalize_export_source_record(source_records.get(path))
        if source_record is not None:
            return source_record

        lazy_source = get_prepared_path_source(path)
        archive_path = str((lazy_source or {}).get("archive_path", "")).strip()
        if archive_path:
            return {
                "kind": "archive",
                "source_path": os.path.abspath(archive_path),
            }

        project_file = source_project_file or getattr(comic_translate, "project_file", None)
        temp_dir = getattr(comic_translate, "temp_dir", None)
        abs_path = os.path.abspath(path)
        if project_file and temp_dir:
            abs_temp_dir = os.path.abspath(temp_dir)
            prefix = abs_temp_dir if abs_temp_dir.endswith(os.sep) else f"{abs_temp_dir}{os.sep}"
            if abs_path == abs_temp_dir or abs_path.startswith(prefix):
                return {
                    "kind": "file",
                    "source_path": os.path.abspath(project_file),
                }

        return {
            "kind": "file",
            "source_path": abs_path,
        }

    page_export_sources = {
        file_path: resolve_page_export_source(file_path)
        for file_path in comic_translate.image_files
    }

    manifest = {
        "current_image_index": comic_translate.curr_img_idx,
        "original_image_files": comic_translate.image_files,
        "page_export_sources": page_export_sources,
        "current_history_index": comic_translate.current_history_index,
        "displayed_images": list(comic_translate.displayed_images),
        "loaded_images": comic_translate.loaded_images,
        "llm_extra_context": comic_translate.settings_page.get_llm_settings().get("extra_context", ""),
        "llm_project_glossary": saved_project_glossary,
        "project_tool_selections": saved_project_tool_selections,
        "webtoon_mode": comic_translate.webtoon_mode,
        "webtoon_view_state": comic_translate.image_viewer.webtoon_view_state,
        "latest_automatic_report": comic_translate.batch_report_ctrl.export_latest_report_for_project(),
        PROJECT_CHECKPOINT_REFERENCE_KEY: saved_checkpoint_reference.to_dict(),
        **normalize_project_output_preferences(
            getattr(comic_translate, "project_output_preferences", default_project_output_preferences())
        ),
        "unique_images": ensure_string_keys(unique_images),
    }
    manifest_blob = msgpack.packb(manifest, default=encoder.encode, use_bin_type=True)

    try:
        with conn_lock:
            with conn:
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES(?, ?)",
                    ("project_format_version", "2"),
                )

                current_manifest_row = conn.execute(
                    "SELECT manifest_blob FROM project_manifest WHERE id = 1"
                ).fetchone()
                if not current_manifest_row or current_manifest_row[0] != manifest_blob:
                    conn.execute(
                        "INSERT OR REPLACE INTO project_manifest(id, manifest_blob) VALUES(1, ?)",
                        (sqlite3.Binary(manifest_blob),),
                    )

                existing_rows = {
                    row[0]: row[1]
                    for row in conn.execute("SELECT page_path, row_blob FROM page_state")
                }
                new_keys = set(page_rows.keys())
                old_keys = set(existing_rows.keys())
                for removed in old_keys - new_keys:
                    conn.execute("DELETE FROM page_state WHERE page_path = ?", (removed,))

                for page_path, row_blob in page_rows.items():
                    old_blob = existing_rows.get(page_path)
                    if old_blob != row_blob:
                        conn.execute(
                            "INSERT OR REPLACE INTO page_state(page_path, row_blob) VALUES(?, ?)",
                            (page_path, sqlite3.Binary(row_blob)),
                        )

                # Blobs are already streamed to the DB by add_blob_if_needed.

                for src_path, (size, mtime_ns, blob_hash) in fingerprint_updates.items():
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO source_fingerprints(path, size, mtime_ns, hash)
                        VALUES(?, ?, ?, ?)
                        """,
                        (src_path, size, mtime_ns, blob_hash),
                    )

    finally:
        conn.close()
    try:
        close_cached_connection(file_name)
        os.replace(temp_db_path, file_name)
        if update_project_reference:
            comic_translate.project_checkpoint_reference = (
                saved_checkpoint_reference.to_dict()
            )
            comic_translate.project_checkpoint_reference_persisted = True
            comic_translate.project_checkpoint_warning = ""
    except Exception:
        if os.path.exists(temp_db_path):
            try:
                os.remove(temp_db_path)
            except OSError:
                pass
        raise


def _materialize_from_manifest_and_pages(
    comic_translate: "ComicTranslate",
    project_file: str,
    manifest: dict,
    page_rows: dict[str, dict],
):
    normalize_tool_selections = getattr(
        getattr(comic_translate, "settings_page", None),
        "normalize_project_tool_selections",
        None,
    )
    raw_tool_selections = manifest.get("project_tool_selections")
    if raw_tool_selections is not None and not callable(normalize_tool_selections):
        raise ValueError("Invalid project tool selections.")
    project_tool_selections = (
        normalize_tool_selections(raw_tool_selections)
        if callable(normalize_tool_selections)
        else None
    )
    load_checkpoint_reference_into_project(
        comic_translate,
        project_file,
        manifest.get(PROJECT_CHECKPOINT_REFERENCE_KEY),
    )
    if not hasattr(comic_translate, "temp_dir"):
        comic_translate.temp_dir = make_project_load_temp_dir(project_file)

    image_data = comic_translate.image_data
    temp_dir = comic_translate.temp_dir
    in_memory_history = comic_translate.in_memory_history
    image_history = comic_translate.image_history
    original_to_temp: dict[str, str] = {}

    os.makedirs(temp_dir, exist_ok=True)
    unique_images_dir = os.path.join(temp_dir, "unique_images")
    unique_patches_dir = os.path.join(temp_dir, "unique_patches")
    os.makedirs(unique_images_dir, exist_ok=True)
    os.makedirs(unique_patches_dir, exist_ok=True)

    unique_images = manifest.get("unique_images", {})

    img_id_to_usage: dict[int, list[tuple]] = {}
    for page_path, row in page_rows.items():
        img_data_ref = row.get("image_data_ref")
        if img_data_ref is not None:
            img_id_to_usage.setdefault(int(img_data_ref), []).append(("image_data", page_path))

        img_file_ref = row.get("image_file_ref")
        if img_file_ref is not None:
            img_id_to_usage.setdefault(int(img_file_ref), []).append(("image_files", page_path))

        for idx, img_id in enumerate(row.get("in_memory_history_refs", []) or []):
            img_id_to_usage.setdefault(int(img_id), []).append(("in_memory_history", page_path, idx))

        for idx, img_id in enumerate(row.get("image_history_refs", []) or []):
            img_id_to_usage.setdefault(int(img_id), []).append(("image_history", page_path, idx))

    for img_id_str, meta in unique_images.items():
        img_id = int(img_id_str)
        if img_id not in img_id_to_usage:
            continue

        if isinstance(meta, dict):
            blob_hash = str(meta.get("hash", ""))
            file_name_hint = str(meta.get("name", f"{img_id}.img"))
        else:
            blob_hash = str(meta)
            file_name_hint = f"{img_id}.img"

        # Preserve user-facing base names (no numeric prefix) while avoiding collisions
        # by isolating each materialized image into its own id-specific subdirectory.
        safe_name = os.path.basename(file_name_hint) or f"{img_id}.img"
        img_dir = os.path.join(unique_images_dir, str(img_id))
        os.makedirs(img_dir, exist_ok=True)
        img_disk_path = os.path.join(img_dir, safe_name)
        register_lazy_blob_path(project_file, img_disk_path, blob_hash)

        for usage in img_id_to_usage[img_id]:
            usage_type = usage[0]
            if usage_type == "image_data":
                file_path = usage[1]
                # Keep image_data lazy on project load; load_image() reads from
                # image_history/current path when needed.
                image_data[file_path] = None
            elif usage_type == "image_files":
                file_path = usage[1]
                original_to_temp[file_path] = img_disk_path
            elif usage_type == "in_memory_history":
                file_path, idx = usage[1], usage[2]
                in_memory_history.setdefault(file_path, [])
                history = in_memory_history[file_path]
                while len(history) <= idx:
                    history.append(None)
                # Keep history cache lazy (None placeholders). Undo/redo already
                # falls back to reading from image_history paths on demand.
                history[idx] = None
            elif usage_type == "image_history":
                file_path, idx = usage[1], usage[2]
                image_history.setdefault(file_path, [])
                history = image_history[file_path]
                while len(history) <= idx:
                    history.append(None)
                history[idx] = img_disk_path

    comic_translate.curr_img_idx = manifest.get("current_image_index", 0)
    comic_translate.webtoon_mode = manifest.get("webtoon_mode", False)
    comic_translate.image_viewer.webtoon_view_state = manifest.get("webtoon_view_state", {})

    original_image_files = manifest.get("original_image_files", [])
    comic_translate.image_files = [original_to_temp.get(file, file) for file in original_image_files]
    saved_export_sources = manifest.get("page_export_sources", {}) or {}
    comic_translate.export_source_by_path = {
        original_to_temp.get(page_path, page_path): normalized
        for page_path, source in saved_export_sources.items()
        for normalized in [normalize_export_source_record(source)]
        if normalized is not None
    }

    comic_translate.image_states = {
        original_to_temp.get(page, page): (row.get("image_state", {}) or {})
        for page, row in page_rows.items()
    }

    current_history_index = manifest.get("current_history_index", {})
    comic_translate.current_history_index = {
        original_to_temp.get(file, file): index for file, index in current_history_index.items()
    }

    displayed_images = manifest.get("displayed_images", [])
    comic_translate.displayed_images = set(original_to_temp.get(i, i) for i in displayed_images)

    comic_translate.image_data = {
        original_to_temp.get(file, file): img for file, img in image_data.items()
    }

    restored_loaded_images = [
        original_to_temp.get(file, file) for file in manifest.get("loaded_images", [])
    ]
    materialized_image_paths = {
        path for path, img in comic_translate.image_data.items() if img is not None
    }
    comic_translate.loaded_images = [
        path
        for path in restored_loaded_images
        if path in comic_translate.image_files and path in materialized_image_paths
    ]

    comic_translate.in_memory_history = {
        original_to_temp.get(file, file): imgs for file, imgs in in_memory_history.items()
    }

    comic_translate.image_history = {
        original_to_temp.get(file_path, file_path): history_list
        for file_path, history_list in image_history.items()
    }

    reconstructed: dict[str, list[dict]] = {}
    for page_path, row in page_rows.items():
        patch_list = row.get("patches") or []
        if not patch_list:
            continue

        new_list: list[dict] = []
        page_folder = os.path.join(unique_patches_dir, os.path.basename(page_path))
        os.makedirs(page_folder, exist_ok=True)
        for idx, patch in enumerate(patch_list):
            png_hash = patch.get("png_hash")
            if not png_hash:
                continue

            ext = ".png"
            if not str(ext).startswith("."):
                ext = f".{ext}"
            patch_disk_path = os.path.join(page_folder, f"{idx}_{png_hash[:12]}{ext}")
            register_lazy_blob_path(project_file, patch_disk_path, str(png_hash))

            new_list.append(
                {
                    "bbox": patch["bbox"],
                    "png_path": patch_disk_path,
                    "hash": patch["hash"],
                    "kind": normalize_patch_kind(patch.get("kind", PATCH_KIND_INPAINT)),
                    "order": int(patch.get("order", idx + 1) or (idx + 1)),
                }
            )

        if new_list:
            reconstructed[page_path] = new_list

    comic_translate.image_patches = {
        original_to_temp.get(page, page): plist for page, plist in reconstructed.items()
    }

    latest_report = manifest.get("latest_automatic_report")
    if latest_report:
        latest_report = dict(latest_report)
        latest_report["paths"] = [
            original_to_temp.get(path, path) for path in latest_report.get("paths", [])
        ]
        latest_report["retry_paths"] = [
            original_to_temp.get(path, path)
            for path in latest_report.get("retry_paths", [])
        ]
        normalized_entries = []
        for entry in latest_report.get("skipped_entries", []):
            normalized = dict(entry)
            image_path = normalized.get("image_path")
            if image_path:
                normalized["image_path"] = original_to_temp.get(image_path, image_path)
            normalized_entries.append(normalized)
        latest_report["skipped_entries"] = normalized_entries
    comic_translate.batch_report_ctrl.import_latest_report_from_project(
        latest_report,
        refresh=False,
    )
    comic_translate.project_output_preferences = normalize_project_output_preferences(
        {
            "output_use_global": manifest.get("output_use_global"),
            "output_target": manifest.get("output_target"),
            "output_image_format": manifest.get("output_image_format"),
            "output_archive_format": manifest.get("output_archive_format"),
            "output_archive_image_format": manifest.get("output_archive_image_format"),
            "output_archive_compression_level": manifest.get("output_archive_compression_level"),
            "output_format_override_mode": manifest.get("output_format_override_mode"),
            "output_format_override_value": manifest.get("output_format_override_value"),
            "output_preset_override_mode": manifest.get("output_preset_override_mode"),
            "output_preset_override_value": manifest.get("output_preset_override_value"),
        }
    )
    comic_translate.project_glossary = normalize_project_glossary(
        manifest.get("llm_project_glossary")
    )
    comic_translate.project_tool_selections = project_tool_selections

    return manifest.get("llm_extra_context", "")


def _load_from_legacy_state_blob(
    comic_translate: "ComicTranslate",
    file_name: str,
    conn: sqlite3.Connection,
    decoder: ProjectDecoder,
):
    row = conn.execute("SELECT state_blob FROM project_state WHERE id = 1").fetchone()
    if row is None or row[0] is None:
        raise ValueError("Invalid v2 project: missing project manifest/state")

    state = msgpack.unpackb(row[0], object_hook=decoder.decode, strict_map_key=True)

    page_rows: dict[str, dict] = {}
    image_states = state.get("image_states", {})
    image_patches = state.get("image_patches", {})
    for page_path in set(image_states.keys()) | set(image_patches.keys()):
        page_rows[page_path] = {
            "image_state": image_states.get(page_path, {}),
            "image_file_ref": state.get("image_files_references", {}).get(page_path),
            "image_data_ref": state.get("image_data_references", {}).get(page_path),
            "image_history_refs": state.get("image_history_references", {}).get(page_path, []),
            "in_memory_history_refs": state.get("in_memory_history_references", {}).get(page_path, []),
            "patches": image_patches.get(page_path, []),
        }

    manifest = {
        "current_image_index": state.get("current_image_index", 0),
        "original_image_files": state.get("original_image_files", []),
        "page_export_sources": state.get("page_export_sources", {}),
        "current_history_index": state.get("current_history_index", {}),
        "displayed_images": state.get("displayed_images", []),
        "loaded_images": state.get("loaded_images", []),
        "llm_extra_context": state.get("llm_extra_context", ""),
        "llm_project_glossary": state.get("llm_project_glossary", []),
        "project_tool_selections": state.get("project_tool_selections"),
        "webtoon_mode": state.get("webtoon_mode", False),
        "webtoon_view_state": state.get("webtoon_view_state", {}),
        "latest_automatic_report": state.get("latest_automatic_report"),
        PROJECT_CHECKPOINT_REFERENCE_KEY: state.get(
            PROJECT_CHECKPOINT_REFERENCE_KEY
        ),
        "output_use_global": state.get("output_use_global"),
        "output_target": state.get("output_target"),
        "output_image_format": state.get("output_image_format"),
        "output_archive_format": state.get("output_archive_format"),
        "output_archive_image_format": state.get("output_archive_image_format"),
        "output_archive_compression_level": state.get("output_archive_compression_level"),
        "output_format_override_mode": state.get("output_format_override_mode"),
        "output_format_override_value": state.get("output_format_override_value"),
        "output_preset_override_mode": state.get("output_preset_override_mode"),
        "output_preset_override_value": state.get("output_preset_override_value"),
        "unique_images": state.get("unique_images", {}),
    }

    return _materialize_from_manifest_and_pages(comic_translate, file_name, manifest, page_rows)


def load_state_from_proj_file_v2(comic_translate: "ComicTranslate", file_name: str):
    decoder = ProjectDecoder()
    conn, conn_lock = _get_cached_connection(file_name)
    with conn_lock:
        manifest_row = conn.execute("SELECT manifest_blob FROM project_manifest WHERE id = 1").fetchone()
        if manifest_row is None or manifest_row[0] is None:
            return _load_from_legacy_state_blob(comic_translate, file_name, conn, decoder)

        manifest = msgpack.unpackb(manifest_row[0], object_hook=decoder.decode, strict_map_key=True)
        page_rows = {
            row[0]: msgpack.unpackb(row[1], object_hook=decoder.decode, strict_map_key=True)
            for row in conn.execute("SELECT page_path, row_blob FROM page_state")
        }
        return _materialize_from_manifest_and_pages(comic_translate, file_name, manifest, page_rows)
