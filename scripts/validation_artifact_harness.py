#!/usr/bin/env python3
"""Create and verify private, classified validation-artifact runs.

This harness deliberately writes only below the ignored
``banchmark_result_log/`` root.  It is for benchmark, debug, migration, and
implementation evidence, never for product output selected by an end user.

There are two normal entry points:

* Python scripts call :func:`select_managed_output_directory`; when no output
  directory is supplied, it creates a classified run and finalizes a manifest.
* Shell/PowerShell experiments call ``run``.  The child receives
  ``CT_VALIDATION_OUTPUT_DIR`` and its stdout/stderr are retained with the run.

The manifest contains relative paths and filesystem metadata.  Large media and
model files are recorded but not re-hashed by default, so image/model evidence
is kept without turning finalization into a second benchmark run.  Small
documents are always hashed even when a caller deliberately sets a low size
limit.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping, Sequence
import uuid


ARTIFACT_SCHEMA_VERSION = 2
ARCHIVE_DIRECTORY_NAME = "banchmark_result_log"
MANAGED_RUNS_DIRECTORY_NAME = "managed-runs"
ARTIFACT_DIRECTORY_NAME = "artifacts"
LOG_DIRECTORY_NAME = "logs"
MANIFEST_FILE_NAME = "artifact-manifest.json"
EVENTS_FILE_NAME = "events.jsonl"
RUN_REPORT_JSON_NAME = "run-report.json"
RUN_REPORT_MARKDOWN_NAME = "run-report.md"
DEFAULT_HASH_LIMIT_BYTES = 8 * 1024 * 1024
FINAL_RUN_STATUSES = frozenset(
    {
        "completed",
        "failed",
        "cancelled",
        "timed_out",
        "interrupted",
        "report_failed",
        "publish_failed",
    }
)
ALWAYS_HASH_EXTENSIONS = frozenset(
    {
        ".csv",
        ".ini",
        ".json",
        ".jsonl",
        ".md",
        ".toml",
        ".txt",
        ".yaml",
        ".yml",
    }
)

CATEGORY_NAMES = frozenset(
    {
        "10-gemma-translation",
        "20-paddle-ocr",
        "30-mangalmm-coo",
        "40-inpaint-mask-render",
        "50-cache-checkpoint",
        "60-runtime-release",
        "70-project-output",
        "80-pr-governance",
        "90-cross-cutting",
    }
)

_SAFE_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
class ArtifactHarnessError(RuntimeError):
    """Raised when an artifact run cannot be created or verified safely."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_archive_root() -> Path:
    return repository_root() / ARCHIVE_DIRECTORY_NAME


def _relative_to(path: Path, root: Path) -> Path:
    try:
        return path.relative_to(root)
    except ValueError as exc:
        raise ArtifactHarnessError(f"Path escaped validation archive: {path}") from exc


def _assert_archive_root(archive_root: Path) -> Path:
    configured_root = default_archive_root()
    if archive_root.absolute() != configured_root.absolute():
        raise ArtifactHarnessError(
            "Validation archive root must be the repository's ignored "
            f"'{ARCHIVE_DIRECTORY_NAME}' directory."
        )
    if configured_root.is_symlink():
        raise ArtifactHarnessError("Validation archive root cannot be a symbolic link.")
    if configured_root.exists() and not configured_root.is_dir():
        raise ArtifactHarnessError("Validation archive root must be a directory.")
    if not _is_ignored_by_git(configured_root):
        raise ArtifactHarnessError(
            f"Validation archive root is not ignored by Git: {ARCHIVE_DIRECTORY_NAME}"
        )
    try:
        configured_root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ArtifactHarnessError("Unable to create the private validation archive root.") from exc
    return configured_root.resolve()


def _is_ignored_by_git(path: Path) -> bool:
    """Return whether the canonical private archive is ignored in this checkout."""

    root = repository_root().resolve()
    try:
        relative_path = path.resolve().relative_to(root).as_posix()
    except ValueError:
        return False
    if not relative_path.endswith("/"):
        relative_path += "/"
    try:
        completed = subprocess.run(
            ["git", "check-ignore", "-q", "--", relative_path],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return False
    return completed.returncode == 0


def _validate_component(value: str, *, field_name: str) -> str:
    candidate = str(value or "").strip()
    if not _SAFE_COMPONENT_RE.fullmatch(candidate):
        raise ArtifactHarnessError(
            f"{field_name} must be 1-96 ASCII letters, digits, '.', '_' or '-', "
            "and cannot contain a path separator."
        )
    return candidate


def _git_value(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repository_root(),
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    return completed.stdout.strip() if completed.returncode == 0 else ""


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.partial-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    try:
        with open(temporary, "xb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _atomic_write_text(path: Path, content: str) -> None:
    temporary = path.with_name(f".{path.name}.partial-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(temporary, "x", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metadata_record(path: Path, *, root: Path, hash_limit_bytes: int) -> dict[str, Any]:
    stat = path.lstat()
    relative_path = _relative_to(path, root).as_posix()
    if path.is_symlink():
        try:
            target = os.readlink(path)
        except OSError:
            target = ""
        return {
            "path": relative_path,
            "kind": "symlink",
            "target": target,
            "size": 0,
            "creation_time_ns": getattr(stat, "st_birthtime_ns", stat.st_ctime_ns),
            "modified_time_ns": stat.st_mtime_ns,
            "access_time_ns": stat.st_atime_ns,
            "mode": stat.st_mode,
            "file_attributes": getattr(stat, "st_file_attributes", None),
            "sha256": None,
            "hash_state": "not-applicable",
        }

    if path.is_dir():
        kind = "directory"
        size = 0
        digest: str | None = None
        hash_state = "not-applicable"
    elif path.is_file():
        kind = "file"
        size = stat.st_size
        if path.suffix.lower() in ALWAYS_HASH_EXTENSIONS:
            digest = _sha256_file(path)
            hash_state = "recorded-document"
        elif size <= hash_limit_bytes:
            digest = _sha256_file(path)
            hash_state = "recorded"
        else:
            digest = None
            hash_state = "size-limit"
    else:
        kind = "other"
        size = stat.st_size
        digest = None
        hash_state = "not-applicable"

    return {
        "path": relative_path,
        "kind": kind,
        "size": size,
        "creation_time_ns": getattr(stat, "st_birthtime_ns", stat.st_ctime_ns),
        "modified_time_ns": stat.st_mtime_ns,
        "access_time_ns": stat.st_atime_ns,
        "mode": stat.st_mode,
        "file_attributes": getattr(stat, "st_file_attributes", None),
        "sha256": digest,
        "hash_state": hash_state,
    }


def _iter_tree(root: Path) -> Iterable[Path]:
    """Yield all descendants without following links or escaping the run root."""

    for current, directories, files in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        entries = [*directories, *files]
        for name in sorted(entries):
            child = current_path / name
            yield child
        directories[:] = [
            name for name in directories if not (current_path / name).is_symlink()
        ]


def _collect_entries(run_root: Path, *, hash_limit_bytes: int) -> list[dict[str, Any]]:
    manifest_path = run_root / MANIFEST_FILE_NAME
    entries = [
        _metadata_record(path, root=run_root, hash_limit_bytes=hash_limit_bytes)
        for path in _iter_tree(run_root)
        if path != manifest_path and not path.name.startswith(f".{MANIFEST_FILE_NAME}.partial-")
    ]
    return sorted(entries, key=lambda entry: str(entry["path"]))


def _create_managed_run_root(
    *,
    archive_root: Path,
    category: str,
    family: str,
    run_id: str,
) -> Path:
    """Create a run without allowing an ignored archive symlink to escape it."""

    current = archive_root
    for component in (MANAGED_RUNS_DIRECTORY_NAME, category, family):
        candidate = current / component
        if candidate.is_symlink():
            raise ArtifactHarnessError(
                "Managed validation archive directories cannot be symbolic links."
            )
        try:
            candidate.mkdir(exist_ok=True)
        except OSError as exc:
            raise ArtifactHarnessError(
                f"Unable to create managed validation archive directory: {component}"
            ) from exc
        current = candidate.resolve()
        _relative_to(current, archive_root)

    run_root = current / run_id
    if run_root.exists():
        raise ArtifactHarnessError(f"Validation run already exists: {run_root.name}")
    try:
        run_root.mkdir(exist_ok=False)
    except OSError as exc:
        raise ArtifactHarnessError(
            f"Unable to create managed validation run: {run_root.name}"
        ) from exc
    resolved_run_root = run_root.resolve()
    _relative_to(resolved_run_root, archive_root)
    return resolved_run_root


@dataclass
class ManagedArtifactRun:
    """A single private run with a durable, atomic manifest."""

    archive_root: Path
    category: str
    family: str
    run_id: str
    run_root: Path
    artifact_root: Path
    log_root: Path
    manifest_path: Path
    created_utc: str
    hash_limit_bytes: int = DEFAULT_HASH_LIMIT_BYTES
    started_monotonic: float = field(default_factory=time.monotonic, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)

    @classmethod
    def create(
        cls,
        *,
        family: str,
        category: str,
        run_id: str | None = None,
        archive_root: Path | None = None,
        hash_limit_bytes: int = DEFAULT_HASH_LIMIT_BYTES,
    ) -> "ManagedArtifactRun":
        safe_family = _validate_component(family, field_name="family")
        selected_category = str(category or "").strip()
        if selected_category not in CATEGORY_NAMES:
            raise ArtifactHarnessError(
                "A known validation category is required; automatic category inference is not allowed."
            )
        selected_run_id = run_id or (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid.uuid4().hex[:8]
        )
        safe_run_id = _validate_component(selected_run_id, field_name="run_id")
        if hash_limit_bytes < 0:
            raise ArtifactHarnessError("hash_limit_bytes must be non-negative.")

        root = _assert_archive_root(archive_root or default_archive_root())
        run_root = _create_managed_run_root(
            archive_root=root,
            category=selected_category,
            family=safe_family,
            run_id=safe_run_id,
        )
        artifact_root = run_root / ARTIFACT_DIRECTORY_NAME
        log_root = run_root / LOG_DIRECTORY_NAME
        artifact_root.mkdir()
        log_root.mkdir()
        run = cls(
            archive_root=root,
            category=selected_category,
            family=safe_family,
            run_id=safe_run_id,
            run_root=run_root,
            artifact_root=artifact_root,
            log_root=log_root,
            manifest_path=run_root / MANIFEST_FILE_NAME,
            created_utc=_utc_now(),
            hash_limit_bytes=hash_limit_bytes,
        )
        try:
            run._append_event("run_started", status="running", metrics={})
        except OSError as exc:
            run._mark_report_failed(exc)
            raise ArtifactHarnessError("Unable to record the validation run start event.") from exc
        run._write_manifest(status="running", metadata={})
        return run

    def _base_manifest(self, *, status: str, metadata: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "status": status,
            "created_utc": self.created_utc,
            "finished_utc": _utc_now() if status != "running" else None,
            "archive": {
                "category": self.category,
                "family": self.family,
                "run_id": self.run_id,
                "run_path": _relative_to(self.run_root, self.archive_root).as_posix(),
                "artifact_path": _relative_to(self.artifact_root, self.run_root).as_posix(),
            },
            "provenance": {
                "git_head": _git_value("rev-parse", "HEAD"),
                "git_branch": _git_value("branch", "--show-current"),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            },
            "hash_limit_bytes": self.hash_limit_bytes,
            "metadata": dict(metadata),
        }

    def _write_manifest(self, *, status: str, metadata: Mapping[str, Any]) -> None:
        payload = self._base_manifest(status=status, metadata=metadata)
        payload["entries"] = _collect_entries(
            self.run_root,
            hash_limit_bytes=self.hash_limit_bytes,
        )
        _atomic_write_json(self.manifest_path, payload)

    @property
    def events_path(self) -> Path:
        return self.log_root / EVENTS_FILE_NAME

    def _append_event(
        self,
        event: str,
        *,
        status: str,
        metrics: Mapping[str, Mapping[str, Any]],
    ) -> None:
        record = {
            "timestamp_utc": _utc_now(),
            "event": event,
            "status": status,
            "metrics": {key: dict(value) for key, value in metrics.items()},
        }
        with self.events_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _base_metrics(
        self,
        *,
        exit_code: int | None = None,
        metrics: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        measured_exit = exit_code is not None
        result = {
            "wall_time_seconds": {
                "value": round(max(0.0, time.monotonic() - self.started_monotonic), 6),
                "unit": "seconds",
                "source": "python.time.monotonic",
                "status": "measured",
                "reason_code": None,
            },
            "exit_code": {
                "value": exit_code,
                "unit": "exit_code",
                "source": "subprocess.returncode" if measured_exit else "not_observed",
                "status": "measured" if measured_exit else "unavailable",
                "reason_code": None if measured_exit else "process_exit_not_observed",
            },
            "cpu_time_seconds": {
                "value": None,
                "unit": "seconds",
                "source": "not_collected_by_validation_artifact_harness",
                "status": "not_enabled",
                "reason_code": "collection_not_enabled",
            },
            "process_rss_bytes": {
                "value": None,
                "unit": "bytes",
                "source": "not_collected_by_validation_artifact_harness",
                "status": "not_enabled",
                "reason_code": "collection_not_enabled",
            },
            "gpu_vram_bytes": {
                "value": None,
                "unit": "bytes",
                "source": "not_collected_by_validation_artifact_harness",
                "status": "not_enabled",
                "reason_code": "collection_not_enabled",
            },
            "quality_required_units": {
                "value": None,
                "unit": "source_units",
                "source": "not_applicable_to_generic_command",
                "status": "not_applicable",
                "reason_code": "generic_command_has_no_quality_scope",
            },
            "quality_failed_units": {
                "value": None,
                "unit": "source_units",
                "source": "not_applicable_to_generic_command",
                "status": "not_applicable",
                "reason_code": "generic_command_has_no_quality_scope",
            },
            "quality_unjudged_units": {
                "value": None,
                "unit": "source_units",
                "source": "not_applicable_to_generic_command",
                "status": "not_applicable",
                "reason_code": "generic_command_has_no_quality_scope",
            },
            "quality_unmeasured_units": {
                "value": None,
                "unit": "source_units",
                "source": "not_applicable_to_generic_command",
                "status": "not_applicable",
                "reason_code": "generic_command_has_no_quality_scope",
            },
        }
        if metrics:
            for key, metric in metrics.items():
                if not isinstance(metric, Mapping):
                    raise ArtifactHarnessError(f"Invalid metric contract: {key}")
                candidate = dict(metric)
                if set(candidate) != {"value", "unit", "source", "status", "reason_code"}:
                    raise ArtifactHarnessError(f"Invalid metric contract: {key}")
                status = candidate["status"]
                if not isinstance(status, str) or status not in {
                    "measured",
                    "unavailable",
                    "not_enabled",
                    "not_applicable",
                    "failed",
                }:
                    raise ArtifactHarnessError(f"Invalid metric status: {key}")
                if (
                    not isinstance(candidate["unit"], str)
                    or not candidate["unit"]
                    or not isinstance(candidate["source"], str)
                    or not candidate["source"]
                ):
                    raise ArtifactHarnessError(f"A metric requires a unit and source: {key}")
                value = candidate["value"]
                reason = candidate["reason_code"]
                if status == "measured":
                    if (
                        type(value) not in (int, float)
                        or (type(value) is float and not math.isfinite(value))
                        or reason is not None
                    ):
                        raise ArtifactHarnessError(f"A measured metric requires a finite number: {key}")
                elif value is not None or not isinstance(reason, str) or not reason.strip():
                    raise ArtifactHarnessError(f"A non-measured metric requires null and a reason: {key}")
                result[key] = candidate
        return result

    def _render_report(self, *, status: str, metrics: Mapping[str, Mapping[str, Any]]) -> None:
        events: list[dict[str, Any]] = []
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                events.append(json.loads(line))
        report = {
            "schema_version": 1,
            "run_id": self.run_id,
            "scope": {"category": self.category, "family": self.family},
            "git_sha": _git_value("rev-parse", "HEAD") or None,
            "git_ref": _git_value("branch", "--show-current") or None,
            "status": status,
            "started_utc": self.created_utc,
            "finished_utc": events[-1]["timestamp_utc"],
            "events": events,
            "metrics": {key: dict(value) for key, value in metrics.items()},
        }
        _atomic_write_json(self.artifact_root / RUN_REPORT_JSON_NAME, report)
        metric_lines = [
            f"- `{name}`: {metric['value'] if metric['value'] is not None else 'null'} {metric['unit']} "
            f"({metric['status']}; source: `{metric['source']}`; "
            f"reason: `{metric['reason_code'] or 'none'}`)"
            for name, metric in sorted(metrics.items())
        ]
        markdown = "\n".join(
            [
                "# Validation run report",
                "",
                f"- Status: `{status}`",
                f"- Run: `{self.run_id}`",
                f"- Scope: `{self.category}/{self.family}`",
                f"- Git SHA: `{report['git_sha'] or 'unavailable'}`",
                f"- Git ref: `{report['git_ref'] or 'unavailable'}`",
                f"- Started: `{self.created_utc}`",
                f"- Finished: `{report['finished_utc']}`",
                "",
                "## Metrics",
                "",
                *metric_lines,
                "",
            ]
        )
        _atomic_write_text(self.artifact_root / RUN_REPORT_MARKDOWN_NAME, markdown)

    def _mark_report_failed(self, error: BaseException) -> None:
        details = {"error_type": type(error).__name__}
        try:
            self._write_manifest(status="report_failed", metadata=details)
        except OSError:
            pass
        self._closed = True

    def _finalize(
        self,
        status: str,
        *,
        metadata: Mapping[str, Any] | None = None,
        exit_code: int | None = None,
        metrics: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if self._closed:
            return
        if status not in FINAL_RUN_STATUSES:
            raise ArtifactHarnessError(f"Invalid terminal run status: {status}")
        try:
            final_metrics = self._base_metrics(exit_code=exit_code, metrics=metrics)
            self._append_event("run_ended", status=status, metrics=final_metrics)
            self._render_report(status=status, metrics=final_metrics)
            self._write_manifest(status=status, metadata=metadata or {})
        except Exception as exc:
            try:
                self._append_event(
                    "report_generation_failed",
                    status="report_failed",
                    metrics={},
                )
            except OSError:
                pass
            self._mark_report_failed(exc)
            raise ArtifactHarnessError("Unable to finalize the validation run report.") from exc
        self._closed = True

    def complete(
        self,
        *,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        details = dict(metadata or {})
        self._finalize(
            "completed",
            metadata=details,
            exit_code=details.get("exit_code") if isinstance(details.get("exit_code"), int) else None,
            metrics=metrics,
        )

    def fail(
        self,
        error: BaseException | str,
        *,
        metadata: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        details = dict(metadata or {})
        details["error_type"] = type(error).__name__ if isinstance(error, BaseException) else "Error"
        details["error_message"] = str(error)[:4096]
        if isinstance(error, KeyboardInterrupt):
            self._finalize("cancelled", metadata=details, metrics=metrics)
            return
        if isinstance(error, InterruptedError):
            self._finalize("interrupted", metadata=details, metrics=metrics)
            return
        if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)):
            self._finalize("timed_out", metadata=details, metrics=metrics)
            return
        self._finalize(
            "failed",
            metadata=details,
            exit_code=details.get("exit_code") if isinstance(details.get("exit_code"), int) else None,
            metrics=metrics,
        )

    def cancel(self, *, metadata: Mapping[str, Any] | None = None) -> None:
        self._finalize("cancelled", metadata=metadata)

    def timeout(self, *, metadata: Mapping[str, Any] | None = None) -> None:
        self._finalize("timed_out", metadata=metadata)

    def interrupt(self, *, metadata: Mapping[str, Any] | None = None) -> None:
        self._finalize("interrupted", metadata=metadata)

    def report_failed(self, error: BaseException) -> None:
        self._finalize("report_failed", metadata={"error_type": type(error).__name__})

    def publish_failed(self, error: BaseException) -> None:
        self._finalize("publish_failed", metadata={"error_type": type(error).__name__})

    def verify(self) -> list[str]:
        """아카이브 무결성만 검증하며 성공 여부는 manifest status로 확인한다."""
        return verify_run(self.run_root)


def select_managed_output_directory(
    *,
    family: str,
    category: str,
    explicit_output_directory: Path | None = None,
) -> tuple[Path, ManagedArtifactRun | None]:
    """Choose an output directory for a script without changing explicit overrides.

    A parent ``run`` command owns the manifest when it provides
    ``CT_VALIDATION_OUTPUT_DIR``.  Direct script execution creates a complete
    managed run.  An explicit ``--output-dir`` remains a deliberate local
    override and therefore does not create a second manifest beside user data.
    """

    if explicit_output_directory is not None:
        return explicit_output_directory.resolve(), None

    inherited = str(os.environ.get("CT_VALIDATION_OUTPUT_DIR", "") or "").strip()
    if inherited:
        output_root = Path(inherited).resolve()
        archive_root = _assert_archive_root(default_archive_root())
        inherited_run_root = str(os.environ.get("CT_VALIDATION_RUN_ROOT", "") or "").strip()
        if not inherited_run_root:
            raise ArtifactHarnessError(
                "CT_VALIDATION_OUTPUT_DIR requires CT_VALIDATION_RUN_ROOT from the managed runner."
            )
        run_root = Path(inherited_run_root).resolve()
        run_category, run_family, _ = _assert_managed_run_root(run_root, archive_root)
        safe_family = _validate_component(family, field_name="family")
        expected_family = str(os.environ.get("CT_VALIDATION_FAMILY", "") or "").strip()
        expected_category = str(os.environ.get("CT_VALIDATION_CATEGORY", "") or "").strip()
        if (
            expected_family != safe_family
            or expected_category != category
            or run_family != safe_family
            or run_category != category
        ):
            raise ArtifactHarnessError(
                "Managed child category and family must match the parent validation run."
            )
        if output_root != run_root / ARTIFACT_DIRECTORY_NAME or not output_root.is_dir():
            raise ArtifactHarnessError(
                "CT_VALIDATION_OUTPUT_DIR must be the managed run's artifacts directory."
            )
        return output_root, None

    run = ManagedArtifactRun.create(family=family, category=category)
    return run.artifact_root, run


def _entry_comparable(entry: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        entry.get("kind"),
        entry.get("size"),
        entry.get("creation_time_ns"),
        entry.get("modified_time_ns"),
        entry.get("mode"),
        entry.get("file_attributes"),
        entry.get("sha256"),
        entry.get("hash_state"),
        entry.get("target"),
    )


def _assert_managed_run_root(run_root: Path, archive_root: Path) -> tuple[str, str, str]:
    """Reject arbitrary archive descendants passed to verification or child scripts."""

    relative = _relative_to(run_root, archive_root)
    parts = relative.parts
    if (
        len(parts) != 4
        or parts[0] != MANAGED_RUNS_DIRECTORY_NAME
        or parts[1] not in CATEGORY_NAMES
        or not _SAFE_COMPONENT_RE.fullmatch(parts[2])
        or not _SAFE_COMPONENT_RE.fullmatch(parts[3])
    ):
        raise ArtifactHarnessError(
            "Managed run root must be managed-runs/<category>/<family>/<run-id>."
        )
    return parts[1], parts[2], parts[3]


def verify_run(run_root: Path) -> list[str]:
    """아카이브 무결성 오류를 반환하며 빈 목록은 작업 성공을 뜻하지 않는다."""

    root = run_root.resolve()
    try:
        _assert_managed_run_root(root, _assert_archive_root(default_archive_root()))
    except ArtifactHarnessError as exc:
        return [str(exc)]
    manifest_path = root / MANIFEST_FILE_NAME
    if not manifest_path.is_file():
        return [f"Missing manifest: {MANIFEST_FILE_NAME}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Unreadable manifest: {exc}"]

    schema_version = manifest.get("schema_version", 1)
    status = manifest.get("status")
    if status not in FINAL_RUN_STATUSES:
        return [f"Run is not finalized: {status or 'missing status'}"]
    if schema_version not in {1, ARTIFACT_SCHEMA_VERSION}:
        return [f"Unsupported manifest schema version: {schema_version}"]

    limit = int(manifest.get("hash_limit_bytes", DEFAULT_HASH_LIMIT_BYTES))
    expected = {
        str(entry.get("path")): entry
        for entry in manifest.get("entries", [])
        if isinstance(entry, Mapping) and str(entry.get("path", ""))
    }
    actual = {
        str(entry["path"]): entry
        for entry in _collect_entries(root, hash_limit_bytes=limit)
    }
    errors: list[str] = []
    for path in sorted(expected.keys() - actual.keys()):
        errors.append(f"Missing archived entry: {path}")
    for path in sorted(actual.keys() - expected.keys()):
        errors.append(f"Unexpected archived entry: {path}")
    for path in sorted(expected.keys() & actual.keys()):
        if _entry_comparable(expected[path]) != _entry_comparable(actual[path]):
            errors.append(f"Metadata mismatch: {path}")
    if schema_version >= 2:
        report_json = root / ARTIFACT_DIRECTORY_NAME / RUN_REPORT_JSON_NAME
        report_markdown = root / ARTIFACT_DIRECTORY_NAME / RUN_REPORT_MARKDOWN_NAME
        events_path = root / LOG_DIRECTORY_NAME / EVENTS_FILE_NAME
        if not report_json.is_file() or not report_markdown.is_file() or not events_path.is_file():
            errors.append("Run report or event journal is missing.")
        else:
            try:
                report = json.loads(report_json.read_text(encoding="utf-8"))
                events = [
                    json.loads(line)
                    for line in events_path.read_text(encoding="utf-8").splitlines()
                ]
            except (OSError, json.JSONDecodeError):
                errors.append("Run report or event journal is unreadable.")
            else:
                if report.get("status") != status or not events:
                    errors.append("Run report status does not match the manifest.")
                if events[-1].get("event") != "run_ended" or events[-1].get("status") != status:
                    errors.append("Event journal has no matching terminal event.")
    return errors


def _run_command(args: argparse.Namespace) -> int:
    command = list(args.command or [])
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ArtifactHarnessError("run requires a command after '--'.")
    run = ManagedArtifactRun.create(
        family=args.family,
        category=args.category,
        run_id=args.run_id,
    )
    environment = os.environ.copy()
    environment.update(
        {
            "CT_VALIDATION_OUTPUT_DIR": str(run.artifact_root),
            "CT_VALIDATION_RUN_ROOT": str(run.run_root),
            "CT_VALIDATION_RUN_ID": run.run_id,
            "CT_VALIDATION_CATEGORY": run.category,
            "CT_VALIDATION_FAMILY": run.family,
        }
    )
    cwd = Path(args.cwd).resolve() if args.cwd else repository_root()
    stdout_path = run.log_root / "stdout.log"
    stderr_path = run.log_root / "stderr.log"
    try:
        with stdout_path.open("w", encoding="utf-8", errors="replace") as stdout, stderr_path.open(
            "w", encoding="utf-8", errors="replace"
        ) as stderr:
            completed = subprocess.run(
                command,
                cwd=cwd,
                env=environment,
                check=False,
                stdout=stdout,
                stderr=stderr,
                text=True,
            )
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            run.cancel(metadata={"command_name": Path(command[0]).name})
        elif isinstance(exc, InterruptedError):
            run.interrupt(metadata={"command_name": Path(command[0]).name})
        elif isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
            run.timeout(metadata={"command_name": Path(command[0]).name})
        else:
            run.fail(exc, metadata={"command_name": Path(command[0]).name})
        raise

    metadata = {
        "command_name": Path(command[0]).name,
        "command": command,
        "exit_code": completed.returncode,
    }
    if completed.returncode == 0:
        run.complete(metadata=metadata)
        print(run.run_root)
        return 0
    if completed.returncode < 0:
        run.interrupt(metadata=metadata)
    else:
        run.fail(f"command exited with {completed.returncode}", metadata=metadata)
    print(run.run_root, file=sys.stderr)
    return completed.returncode


def _verify_command(args: argparse.Namespace) -> int:
    try:
        errors = verify_run(Path(args.run_root))
    except Exception:
        # 검사기의 예외 메시지나 traceback에도 비공개 경로가 섞일 수 있다.
        print("[VALIDATION-ARCHIVE] Verification could not finish.", file=sys.stderr)
        return 2
    if errors:
        print(f"[VALIDATION-ARCHIVE] Manifest verification failed. Check failures: {len(errors)}.", file=sys.stderr)
        return 1
    print("Validation artifact manifest verification passed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create classified private validation-artifact runs."
    )
    subparsers = parser.add_subparsers(dest="command_name", required=True)

    run = subparsers.add_parser(
        "run",
        help="Run a command with a classified private artifact directory.",
    )
    run.add_argument("--family", required=True, help="Stable safe run family name.")
    run.add_argument("--category", choices=sorted(CATEGORY_NAMES), required=True)
    run.add_argument("--run-id", help="Optional unique safe run identifier.")
    run.add_argument("--cwd", help="Optional working directory for the child command.")
    run.add_argument("command", nargs=argparse.REMAINDER)
    run.set_defaults(handler=_run_command)

    verify = subparsers.add_parser("verify", help="Verify a finalized private run.")
    verify.add_argument("--run-root", required=True, type=Path)
    verify.set_defaults(handler=_verify_command)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except ArtifactHarnessError as exc:
        print(f"[VALIDATION-ARCHIVE] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
