"""Supervise two fresh short batches in a parent managed validation run.

Pass --driver pointing to the private Qt validation script, --input-manifest,
--settings-manifest and --candidate-sha. The input manifest supplies ordered
page_paths, expected_pages and optional pages with matching image_path and
review metadata for scripts.audit_batch_outputs.audit. Each batch gets private
copies of the inputs. The driver uses CT_VALIDATION_OUTPUT_DIR/jobs/<run_id>.
Exit 3 means both operational checks passed but quality needs review.
The caller must complete
the model-free readiness and ownership audit before launching this command.
Timeout stops the chain and reports a live PID for investigation. Never terminate
workers or remove partial files, checkpoints, containers or external processes.
"""

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path


def read(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def command(*args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def check_candidate(sha):
    if (not re.fullmatch("[0-9a-f]{40}", sha)
            or command("git", "rev-parse", "HEAD") != sha
            or command("git", "status", "--porcelain")):
        raise ValueError("expected clean candidate checkout")


def resources():
    # Compare complete running container identities. Refuse even an apparently
    # idle managed server before invoking application shutdown on this machine.
    containers = command("docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}")
    gpu = command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    names = [row.split()[1] for row in containers.splitlines()]
    managed = {"gemma-local-server", "hunyuanocr-local-server", "mangalmm-local-server",
               "paddleocr-llamacpp", "paddleocr-spotting-llamacpp"}
    return {"containers": sorted(containers.splitlines()), "gpu_pids": gpu.splitlines(),
            "free": not gpu and not any(n in managed or n.startswith("comic-translate-router-")
                                         for n in names)}


@contextmanager
def process_tree(child):
    if os.name != "nt":
        def empty():
            try:
                os.killpg(child.pid, 0)
            except ProcessLookupError:
                return True
            return False

        yield empty
        return

    # No KILL_ON_JOB_CLOSE. The handle is solely for counting descendants,
    # including those reparented after the Qt process has already exited.
    from ctypes import wintypes

    class Accounting(ctypes.Structure):
        _fields_ = [("times", ctypes.c_longlong * 4), ("faults", wintypes.DWORD),
                    ("total", wintypes.DWORD), ("active", wintypes.DWORD),
                    ("terminated", wintypes.DWORD)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    job = wintypes.HANDLE(kernel.CreateJobObjectW(None, None))
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())

    def empty():
        info = Accounting()
        if not kernel.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return info.active == 0

    try:
        if not kernel.AssignProcessToJobObject(job, wintypes.HANDLE(int(child._handle))):
            raise ctypes.WinError(ctypes.get_last_error())
        yield empty
    finally:
        kernel.CloseHandle(job)


def launch(argv, run, timeout, record):
    env = os.environ.copy()
    if os.name == "nt" and sys.prefix != sys.base_prefix:
        # CPython 3.12's Windows venv redirector can terminate descendants
        # when its job closes. Start the interpreter directly with the same
        # venv identity. Check both executable and prefix in the child journal.
        env["__PYVENV_LAUNCHER__"] = sys.executable
        argv = [sys._base_executable, *argv[1:]]
    with (run / "driver.log").open("xb") as log:
        child = subprocess.Popen(argv, env=env, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=os.name != "nt")
        record.update(pid=child.pid, launched_ns=time.time_ns())
        try:
            write(run / "launch.json", record)
            with process_tree(child) as empty:
                child.stdin.write(b"1")
                child.stdin.close()
                try:
                    record["exit_code"] = child.wait(timeout=timeout)
                    record["exited_ns"] = time.time_ns()
                except subprocess.TimeoutExpired:
                    record["timed_out"] = True
                    threading.Thread(target=child.wait, daemon=True).start()
                record["tree_empty"] = empty()
        finally:
            child.stdin.close()
            if child.poll() is None and not record.get("timed_out"):
                threading.Thread(target=child.wait, daemon=True).start()


def check_events(run, record, pages):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text(
        encoding="utf-8").splitlines()]
    if not events or events[0]["event"] != "app_process":
        return False
    for event in events:
        if event["pid"] != record["pid"] or event["run_id"] != run.name:
            raise ValueError("unrelated app event")
    app = events.pop(0)
    if Path(app["prefix"]) != Path(sys.prefix) or Path(app["executable"]) != Path(sys.executable):
        raise ValueError("child used a different Python environment")
    record["started"] = any(e["event"] == "started" for e in events)
    record["saved"] = sum(e["event"] == "saved" for e in events)
    for event in events:
        if event["event"] == "report":
            record["terminal"] = event["terminal"]
            record["report_id"] = event["report_id"]
    expected = ["started", *(["saved"] * pages), "report", "about_to_quit", "qt_returned",
                "shutdown_entered", "shutdown_returned", "driver_returned", "interpreter_exit"]
    if [e["event"] for e in events] != expected:
        return False
    report, _, qt, _, shutdown, driver, _ = events[-7:]
    record["files"] = {e["source"]: e["output"] for e in events if e["event"] == "saved"}
    return (report["terminal"] == report["persisted"] == report["cleanup"] == "completed"
            and qt["code"] == driver["code"] == 0
            and shutdown["workers"] == 0 and shutdown["error"] is False)


def stage_inputs(root, job, manifest):
    # The product may save alongside its source. Never point two attempts at
    # the same writable input directory or reuse the first attempt's outputs.
    if job.resolve() != job:
        raise ValueError("linked job path")
    job.mkdir(parents=True)
    copies = job / "inputs"
    copies.mkdir()
    staged = []
    rows = manifest.get("pages", [{} for _ in manifest["page_paths"]])
    for raw, row in zip(manifest["page_paths"], rows, strict=True):
        source = Path(raw).resolve(strict=True)
        source.relative_to(root)
        if Path(row.get("image_path", raw)).resolve() != source:
            raise ValueError("roster does not match manifest")
        target = copies / source.name
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if row.get("source_sha256", digest) != digest:
            raise ValueError("source pin mismatch")
        staged.append(dict(row, image_path=str(target), source_sha256=digest))
    return dict(manifest, job=job.name, page_paths=[p["image_path"] for p in staged], pages=staged)


def check_output(audit, job, manifest, record):
    report_id = record["report_id"]
    if not isinstance(report_id, str) or not re.fullmatch("[0-9a-f]{32}", report_id):
        raise ValueError("missing report identifier")
    report_path, = (job / "logs/app/runs").glob(f"run_*_{report_id}.json")
    report_path.resolve(strict=True).relative_to(job)
    report = read(report_path)
    if (report["run_id"] != report_id or report["terminal_status"] != "completed"
            or report["report_status"] != "completed" or report["cleanup_status"] != "completed"):
        raise ValueError("wrong or incomplete app report")
    pages = []
    for row in manifest["pages"]:
        output = Path(record["files"][row["image_path"]]).resolve(strict=True)
        output.relative_to(job)
        pages.append(dict(row, output_path=str(output)))
    roster = {"pages": pages, "output_dirs": sorted({str(Path(p["output_path"]).parent) for p in pages})}
    write(job / "roster.json", roster)
    root = job / "audits"
    root.mkdir()
    audit(roster, [report], record["candidate_sha"], root, run_id=job.name)
    verdict = read(root / job.name / "audit.json")
    states = ("passed", "failed", "unassessed")
    if (type(verdict["schema_version"]) is not int or verdict["schema_version"] != 1
            or verdict["candidate_sha"] != record["candidate_sha"] or verdict["run_id"] != job.name
            or verdict["report_ids"] != [report_id]
            or not isinstance(verdict["issues"], list)
            or verdict["storage"] not in states or verdict["quality"] not in states):
        raise ValueError("invalid or stale output verdict")
    record.update(storage=verdict["storage"], quality=verdict["quality"])
    if verdict["storage"] != "passed" or verdict["quality"] == "failed":
        return "failed"
    return verdict["quality"]


def attempt(args, run, job, manifest, record, audit):
    write(run / "input.json", manifest)
    record["before"] = resources()
    if not record["before"]["free"]:
        raise ValueError("resources in use")
    argv = [sys.executable, "-B", "-I", str(Path(__file__).with_name("observe_batch_exit.py")),
            str(args.driver), str(run), str(args.settings_manifest), str(args.timeout)]
    launch(argv, run, args.timeout + args.grace, record)
    record["after"] = resources()
    record["snapshots_match"] = record["before"] == record["after"]
    record["resources_returned"] = (
        type(record.get("exit_code")) is int and not record.get("timed_out")
        and record.get("tree_empty") is True and record["snapshots_match"]
    )
    record["observed_ns"] = time.time_ns()
    natural = (run / "events.jsonl").exists() and check_events(run, record, manifest["expected_pages"])
    record["natural_exit"] = natural and record.get("exit_code") == 0 and record["resources_returned"]
    if record.get("terminal") == "cancelled":
        return "cancelled"
    if record.get("timed_out"):
        return "timed_out"
    if not record["natural_exit"]:
        return "failed"
    return check_output(audit, job, manifest, record)


def pins(args):
    check_candidate(args.candidate_sha)
    return {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
            for name in ("driver", "input_manifest", "settings_manifest")}


def supervise(args, root, audit):
    chain = root / "batch-restart"
    chain.mkdir()
    results = []
    summary = dict(candidate_sha=args.candidate_sha, runs=results, status="failed",
                   operational="failed", d2="unassessed")
    try:
        summary["pins"] = pins(args)
        manifest = read(args.input_manifest)
        pages = manifest["expected_pages"]
        if (type(pages) is not int or pages < 1 or not isinstance(manifest["page_paths"], list)
                or len(manifest["page_paths"]) != pages):
            raise ValueError("invalid batch manifest")
        for _ in range(2):
            run = chain / uuid.uuid4().hex
            run.mkdir()
            job = root / "jobs" / run.name
            record = dict(run_id=run.name, candidate_sha=args.candidate_sha, status="failed")
            results.append(record)
            try:
                if job.exists() or pins(args) != summary["pins"]:
                    raise ValueError("job collision or changed inputs")
                staged = stage_inputs(root, job, manifest)
                hashes = [page["source_sha256"] for page in staged["pages"]]
                if summary.setdefault("source_sha256", hashes) != hashes:
                    raise ValueError("input changed between jobs")
                status = attempt(args, run, job, staged, record, audit)
                if len(results) == 2 and record.get("report_id") == results[0]["report_id"]:
                    raise ValueError("reused app report")
                if pins(args) != summary["pins"]:
                    raise ValueError("candidate or inputs changed")
                record["status"] = status
            except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
                record["error"] = type(exc).__name__
            finally:
                write(run / "result.json", record)
            if record["status"] not in ("passed", "unassessed"):
                summary["status"] = record["status"]
                break
        else:
            summary["restart_confirmed"] = True
            summary["operational"] = "passed"
            summary["status"] = ("passed" if all(r["status"] == "passed" for r in results)
                                 else "unassessed")
    finally:
        write(chain / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-sha", required=True)
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--settings-manifest", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--grace", type=int, default=60)
    args = parser.parse_args()
    if min(args.timeout, args.grace) <= 0:
        parser.error("positive timeouts are required")
    repo = Path(__file__).resolve().parents[1]
    if Path.cwd() != repo:
        parser.error("run from the candidate checkout")
    sys.path.insert(0, str(repo))
    from scripts.audit_batch_outputs import audit

    root = Path(os.environ["CT_VALIDATION_OUTPUT_DIR"]).resolve(strict=True)
    if root != Path(os.environ["CT_VALIDATION_RUN_ROOT"]).resolve(strict=True) / "artifacts":
        parser.error("expected managed artifacts directory")
    result = supervise(args, root, audit)
    return {"passed": 0, "unassessed": 3, "cancelled": 130, "timed_out": 124}.get(result["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
