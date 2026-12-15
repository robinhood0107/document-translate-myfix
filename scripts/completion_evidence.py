"""Read-only completion proposals for the coordinator.

Use one gate per coordinator with the existing ready.select callback. Supply a
fresh queue snapshot per notification. Only the coordinator may persist the
proposal, after rechecking that the same dispatch is still running. Persisted
state prevents replay across restarts. No notification can approve a diff.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Callable

from scripts import validation_artifact_harness as harness


@dataclass(frozen=True)
class Check:
    """Coordinator-pinned run and exact worker_check invocation, including test argv."""

    root: Path
    sha: str
    command: tuple[str, ...]


@dataclass(frozen=True)
class Review:
    """Independent coordinator attestation for this base, diff and integration."""

    task_id: str
    dispatch_id: str
    base: str
    worker: Check
    integration: Check
    diff_reviewed: bool
    diff_included: bool


@dataclass(frozen=True)
class Proposal:
    task_id: str
    dispatch_id: str
    evidence: str
    ready: tuple[str, ...]


def _zero(value: object) -> bool:
    return type(value) is int and value == 0


def _sha(value: str) -> bool:
    return bool(re.fullmatch("[0-9a-f]{40}", value)) and value != "0" * 40


def _read(path: Path) -> str:
    if path.resolve(strict=True) != path:
        raise ValueError("Linked evidence")
    return path.read_text(encoding="utf-8")


def _verified_reference(check: Check) -> str:
    root = check.root
    relative = root.relative_to(harness.default_archive_root())
    if root.resolve(strict=True) != root or harness.verify_run(root):
        raise ValueError("Invalid managed run")

    manifest = json.loads(_read(root / harness.MANIFEST_FILE_NAME))
    artifacts = root / harness.ARTIFACT_DIRECTORY_NAME
    report = json.loads(_read(artifacts / harness.RUN_REPORT_JSON_NAME))
    journal = _read(root / harness.LOG_DIRECTORY_NAME / harness.EVENTS_FILE_NAME)
    events = [json.loads(line) for line in journal.splitlines()]
    metadata = manifest["metadata"]
    scope = {"category": root.parent.parent.name, "family": root.parent.name}
    if (
        manifest["schema_version"] != 2
        or manifest["status"] != "completed"
        or manifest["archive"] != {
            **scope, "run_id": root.name, "run_path": relative.as_posix(),
            "artifact_path": artifacts.name,
        }
        or report["run_id"] != root.name
        or report["scope"] != scope
        or report["events"] != events
        or [(e["event"], e["status"]) for e in events]
        != [("run_started", "running"), ("run_ended", "completed")]
        or not _zero(metadata["exit_code"])
    ):
        raise ValueError("Incomplete run")
    for source in (report, events[-1]):
        metric = source["metrics"]["exit_code"]
        if metric["status"] != "measured" or not _zero(metric["value"]):
            raise ValueError("Missing successful exit")

    # The harness reports its own checkout. Only the child observed the target.
    command = metadata["command"]
    worker = json.loads(_read(artifacts / "worker.json"))
    if (
        not _sha(check.sha)
        or command != list(check.command)
        or len(command) < 5
        or command[1] != "-B"
        or Path(command[2]).name != "worker_check.py"
        or command[3] != check.sha
        or not command[4].strip()
        or not _zero(worker["exit"])
        or worker["start"] != worker["end"]
        or worker["start"]["sha"] != check.sha
        or not _sha(worker["start"]["tree"])
        or any(worker[key]["dirty"] is not False for key in ("start", "end"))
    ):
        raise ValueError("Unverified target")
    return relative.as_posix()


class CompletionGate:
    def __init__(self, select: Callable[[list[dict]], list[str]]):
        self._select = select
        self._proposed: set[str] = set()

    def propose(
        self, tasks: list[dict], notice: dict, review: Review, integration_sha: str
    ) -> Proposal | None:
        """Accept a worker_done normalized to type, outcome, task_id, dispatch_id and sha.

        Pass the current integration SHA separately from the reviewed pins.
        Invalid evidence yields no proposal. Queue errors from select propagate.
        """
        try:
            dispatch = review.dispatch_id
            if (
                notice["type"] != "worker_done"
                or notice["outcome"] != "succeeded"
                or not dispatch.strip()
                or dispatch in self._proposed
                or dispatch != notice["dispatch_id"]
                or not review.task_id.strip()
                or review.task_id != notice["task_id"]
                or not _sha(review.base)
                or review.diff_reviewed is not True
                or review.diff_included is not True
                or notice["sha"] != review.worker.sha
                or integration_sha != review.integration.sha
                or review.worker.root == review.integration.root
            ):
                return None
            queue = deepcopy(tasks)
            matches = [
                t for t in queue
                if t.get("dispatch") == dispatch or t.get("task") == review.task_id
            ]
            if len(matches) != 1:
                return None
            task = matches[0]
            if (
                task["dispatch"] != dispatch
                or task["task"] != review.task_id
                or task["base"] != review.base
                or task["state"] != "running"
                or task.get("evidence")
            ):
                return None
            worker = _verified_reference(review.worker)
            integration = _verified_reference(review.integration)
        except (AttributeError, IndexError, KeyError, OSError, OverflowError, RuntimeError,
                TypeError, ValueError):
            return None

        self._select(queue)  # Detect existing conflicts before releasing resources.
        evidence = f"{review.worker.sha} {worker} {integration_sha} {integration}"
        task.update(state="done", evidence=evidence)
        ready = tuple(self._select(queue))
        self._proposed.add(dispatch)
        return Proposal(review.task_id, dispatch, evidence, ready)
