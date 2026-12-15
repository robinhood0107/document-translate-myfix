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

By default any GPU compute PID blocks launch. Only a reviewed private JSON
snapshot from wddm_snapshot() may be supplied with --idle-baseline and its
independently pinned --idle-baseline-sha256. Never auto-enrol current PIDs.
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
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath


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


def windows_identity(pid):
    """Read both identity fields through the same read-only process handle."""
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = wintypes.HANDLE(kernel.OpenProcess(0x1000, False, wintypes.DWORD(pid)))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        size = wintypes.DWORD(32768)
        path = ctypes.create_unicode_buffer(size.value)
        if not kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        created = (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime
        return dict(pid=pid, created_filetime=created, path=path.value)
    finally:
        kernel.CloseHandle(handle)


GPU_UUID = r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}"
MAX_IDLE_PERCENT = 30
MAX_GROWTH_MIB = 384


def validate_idle(data):
    keys = {"schema_version", "driver_model", "gpu_uuid", "memory_used_mib", "utilization_percent", "processes"}
    if (not isinstance(data, dict) or set(data) != keys
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or data["driver_model"] != "WDDM"
            or not isinstance(data["gpu_uuid"], str) or not re.fullmatch(GPU_UUID, data["gpu_uuid"])
            or type(data["memory_used_mib"]) is not int or data["memory_used_mib"] < 0
            or type(data["utilization_percent"]) is not int
            or not 0 <= data["utilization_percent"] <= MAX_IDLE_PERCENT
            or not isinstance(data["processes"], list) or not data["processes"]):
        raise ValueError("invalid or busy desktop GPU")
    seen = set()
    for row in data["processes"]:
        if (not isinstance(row, dict) or set(row) != {"pid", "created_filetime", "path", "type", "used_memory"}
                or row["type"] != "C+G" or row["used_memory"] != "N/A"
                or type(row["pid"]) is not int or not 0 < row["pid"] <= 0xffffffff or row["pid"] in seen
                or type(row["created_filetime"]) is not int or row["created_filetime"] <= 0
                or not isinstance(row["path"], str) or not PureWindowsPath(row["path"]).is_absolute()):
            raise ValueError("invalid desktop process identity")
        seen.add(row["pid"])
    data["processes"].sort(key=lambda row: row["pid"])
    return data


def wddm_snapshot():
    """Collect a single Windows GPU's desktop identities for private review."""
    if sys.platform != "win32":
        raise ValueError("WDDM requires Windows")
    try:
        devices = ET.fromstring(command("nvidia-smi", "-q", "-x"))
    except ET.ParseError as exc:
        raise ValueError("invalid NVIDIA XML") from exc
    gpu, = devices.findall("gpu")

    def metric(key, unit):
        match = re.fullmatch(r"([0-9]+) " + unit, gpu.findtext(key, ""))
        if not match:
            raise ValueError("missing GPU metric")
        return int(match[1])

    processes = []
    entries, = gpu.findall("processes")
    for entry in entries:
        if (entry.tag != "process_info" or not re.fullmatch(r"[1-9][0-9]{0,9}", entry.findtext("pid", ""))
                or int(entry.findtext("pid")) > 0xffffffff):
            raise ValueError("unidentified GPU work")
        identity = windows_identity(int(entry.findtext("pid")))
        if identity["path"] != entry.findtext("process_name"):
            raise ValueError("driver and Windows process paths differ")
        processes.append(dict(identity, type=entry.findtext("type"), used_memory=entry.findtext("used_memory")))
    # Independently check the compute listing. Never coerce unavailable memory
    # to zero or ignore a PID missing from either view.
    rows = command("nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                   "--format=csv,noheader,nounits")
    if sorted(rows.splitlines()) != sorted(f"{p['pid']}, [N/A]" for p in processes):
        raise ValueError("unverified GPU compute process")
    return validate_idle(dict(schema_version=1, gpu_uuid=gpu.findtext("uuid"),
                              driver_model=gpu.findtext("driver_model/current_dm"),
                              memory_used_mib=metric("fb_memory_usage/used", "MiB"),
                              utilization_percent=metric("utilization/gpu_util", "%"),
                              processes=processes))


def idle_baseline(args):
    path = getattr(args, "idle_baseline", None)
    digest = getattr(args, "idle_baseline_sha256", None)
    if path is None and digest is None:
        return None
    if path is None or not digest:
        raise ValueError("both idle baseline and SHA-256 are required")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("idle baseline pin mismatch")

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate baseline key")
        return obj

    return validate_idle(json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique))


def resources(baseline=None):
    # Compare complete running container identities. Refuse even an apparently
    # idle managed server before invoking application shutdown on this machine.
    containers = command("docker", "ps", "--no-trunc", "--format", "{{.ID}} {{.Names}}")
    ids, names = set(), set()
    for row in containers.splitlines():
        match = re.fullmatch(r"([0-9a-f]{64}) ([A-Za-z0-9][A-Za-z0-9_.-]+)", row)
        if not match or match[1] in ids or match[2].casefold() in names:
            raise ValueError("invalid or duplicate Docker identity")
        ids.add(match[1])
        names.add(match[2].casefold())
    managed = {"gemma-local-server", "hunyuanocr-local-server", "mangalmm-local-server",
               "paddleocr-llamacpp", "paddleocr-spotting-llamacpp",
               "comic-translate-gemma-cache-warm", "comic-translate-gemma-cache-warm-size"}
    free = not any(n in managed or n.startswith("comic-translate-router-") for n in names)
    snapshot = {"containers": sorted(containers.splitlines())}
    if baseline is None:
        gpu = command("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits")
        if gpu:
            return dict(snapshot, gpu_pids=gpu.splitlines(), free=False)
        metrics = command("nvidia-smi", "--query-gpu=uuid,utilization.gpu,memory.used",
                          "--format=csv,noheader,nounits")
        match = re.fullmatch(f"({GPU_UUID}), ([0-9]+), ([0-9]+)", metrics)
        if not match:
            raise ValueError("expected one GPU with measurable utilization and memory")
        return dict(snapshot, gpu_uuid=match[1], gpu_pids=[], free=free and int(match[2]) <= MAX_IDLE_PERCENT,
                    gpu_metrics=dict(utilization_percent=int(match[2]), memory_used_mib=int(match[3])))
    sample = wddm_snapshot()
    # Use the stricter post-job allowance for both readiness and release.
    free = (free and sample["gpu_uuid"] == baseline["gpu_uuid"]
            and sample["processes"] == baseline["processes"]
            and sample["memory_used_mib"] <= baseline["memory_used_mib"] + MAX_GROWTH_MIB)
    return dict(snapshot, gpu_pids=[str(p["pid"]) for p in sample["processes"]], free=free,
                gpu_uuid=sample["gpu_uuid"], processes=sample["processes"], driver_model=sample["driver_model"],
                gpu_metrics={k: sample[k] for k in ("utilization_percent", "memory_used_mib")})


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


def attempt(args, run, job, manifest, record, audit, *, previous=None):
    write(run / "input.json", manifest)
    baseline = idle_baseline(args)

    def observe(phase):
        # Keep fluctuating readings separate from the exact ownership comparison.
        snapshot = resources(baseline)
        if "gpu_metrics" in snapshot:
            metrics = record[f"gpu_{phase}"] = snapshot.pop("gpu_metrics")
            reference = record["gpu_before"] if phase == "after" else previous and previous["gpu_after"]
            if reference and metrics["memory_used_mib"] > reference["memory_used_mib"] + MAX_GROWTH_MIB:
                snapshot["free"] = False
        return snapshot

    record["before"] = observe("before")
    if previous is not None:
        record["restart_snapshots_match"] = previous["after"] == record["before"]
        if not record["restart_snapshots_match"]:
            raise ValueError("resource ownership changed between batches")
    if not record["before"]["free"]:
        raise ValueError("resources in use")
    argv = [sys.executable, "-B", "-I", str(Path(__file__).with_name("observe_batch_exit.py")),
            str(args.driver), str(run), str(args.settings_manifest), str(args.timeout)]
    launch(argv, run, args.timeout + args.grace, record)
    try:
        record["after"] = observe("after")
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        # Preserve original cancellation/timeout even if the final probe fails.
        record["probe_error"] = type(exc).__name__
        record["after"] = None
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
    hashes = {name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
              for name in ("driver", "input_manifest", "settings_manifest")}
    if idle_baseline(args) is not None:
        hashes["idle_baseline"] = args.idle_baseline_sha256
    return hashes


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
                status = attempt(args, run, job, staged, record, audit,
                                 previous=results[0] if len(results) == 2 else None)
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
    parser.add_argument("--idle-baseline", type=Path)
    parser.add_argument("--idle-baseline-sha256")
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
