"""Child adapter for the private Qt validation driver. Run via verify_batch_restart."""

import argparse
import atexit
import importlib.util
import json
import os
import sys
import time
from pathlib import Path


def observe(driver, args, emit):
    # Let the driver isolate the profile, temp directory and settings before
    # importing application code. Keep the original handlers and return values.
    install = driver._install_isolated_qsettings

    def install_observers(*values):
        install(*values)
        sys.path.insert(0, args.repo)
        import comic  # noqa: F401
        from PySide6 import QtWidgets
        from controller import ComicTranslate

        class ObservedApplication(QtWidgets.QApplication):
            def exec(self):
                self.aboutToQuit.connect(lambda: emit("about_to_quit"))
                code = super().exec()
                emit("qt_returned", code=code)
                return code

        QtWidgets.QApplication = ObservedApplication
        start = ComicTranslate._start_batch_process_for_paths
        register = ComicTranslate.register_batch_output
        finalize = ComicTranslate._finalize_batch_report
        shutdown = ComicTranslate.shutdown

        seen = set()

        def observe_file(source, output):
            pair = str(source), str(output)
            if output and Path(output).is_file() and pair not in seen:
                seen.add(pair)
                emit("saved", source=pair[0], output=pair[1])

        def started(self, *a, **kw):
            # Stage-batched renders publish paths through the image summary.
            # The sequential pipeline uses register_batch_output instead.
            update = self.image_ctrl.update_processing_summary

            def updated(file_path, patch=None, **kwargs):
                result = update(file_path, patch, **kwargs)
                observe_file(file_path, (patch or {}).get("translated_page_image_path"))
                return result

            self.image_ctrl.update_processing_summary = updated
            accepted = start(self, *a, **kw)
            if accepted:
                emit("started")
            return accepted

        def saved(self, image_path, output_path):
            accepted = register(self, image_path, output_path)
            if accepted:
                observe_file(image_path, output_path)
            return accepted

        def reported(self, *a, **kw):
            current = self.batch_report_ctrl._current_batch_report or {}
            report_id = current.get("run_report_id")
            report = finalize(self, *a, **kw)
            if report:
                emit("report", report_id=report_id, terminal=report.get("terminal_status"),
                     persisted=report.get("report_status"), cleanup=report.get("cleanup_status"))
            return report

        def stopped(self):
            emit("shutdown_entered")
            result = shutdown(self)
            emit("shutdown_returned", workers=self.threadpool.activeThreadCount(),
                 error=bool(getattr(self, "_last_runtime_shutdown_error", None)))
            return result

        ComicTranslate._start_batch_process_for_paths = started
        ComicTranslate.register_batch_output = saved
        ComicTranslate._finalize_batch_report = reported
        ComicTranslate.shutdown = stopped

    driver._install_isolated_qsettings = install_observers
    return driver._main(args)


def join_job():
    # A Windows venv launcher can spawn the interpreter before Popen returns.
    # Join from the interpreter itself, before importing any driver code.
    if os.name != "nt":
        return sys.stdin.buffer.read(1) == b"1"
    import ctypes
    from ctypes import wintypes

    name = sys.stdin.buffer.read(32).decode("ascii")
    if len(name) != 32:
        return False
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenJobObjectW.restype = wintypes.HANDLE
    job = wintypes.HANDLE(kernel.OpenJobObjectW(1, False, name))  # JOB_OBJECT_ASSIGN_PROCESS
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not kernel.AssignProcessToJobObject(job, wintypes.HANDLE(-1)):
            raise ctypes.WinError(ctypes.get_last_error())
        return True
    finally:
        kernel.CloseHandle(job)


def main():
    if not join_job():
        return 2
    driver_path, root, settings, seconds = sys.argv[1:]
    run = Path(root)
    pid = os.getpid()

    def emit(event, **fields):
        row = dict(event=event, pid=pid, run_id=run.name, time_ns=time.time_ns(), **fields)
        with (run / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    emit("app_process", parent_pid=os.getppid())
    atexit.register(emit, "interpreter_exit")
    spec = importlib.util.spec_from_file_location("validation_driver", driver_path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    args = argparse.Namespace(repo=str(Path.cwd()), mode="batch",
                              input_manifest=str(run / "input.json"),
                              settings_manifest=settings, timeout_seconds=int(seconds))
    code = observe(driver, args, emit)
    emit("driver_returned", code=code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
