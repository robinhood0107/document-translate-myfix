"""Model-free process tests for the short-batch restart supervisor."""

import argparse
import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_batch_restart.py"
spec = importlib.util.spec_from_file_location("verify_batch_restart", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

DRIVER = """
import json, os, subprocess, sys, time, uuid
from pathlib import Path
from types import SimpleNamespace

def _install_isolated_qsettings():
    sys.modules['comic'] = SimpleNamespace()
    sys.modules['controller'] = SimpleNamespace(ComicTranslate=Window)
    sys.modules['PySide6'] = SimpleNamespace(QtWidgets=SimpleNamespace(QApplication=App))

class App:
    def __init__(self):
        self.aboutToQuit = SimpleNamespace(connect=lambda fn: setattr(self, 'quit', fn))

    def exec(self):
        window._start_batch_process_for_paths(['a'])
        (job / 'resume').write_text('checkpoint')
        if mode.startswith('audit_'):
            from PIL import Image
            Image.new('RGB', (4, 4), 'red').save(job / 'page', format='PNG')
        else:
            (job / 'page').write_text('saved')
        if mode == 'stage':
            window.image_ctrl.update_processing_summary(source, {'translated_page_image_path': job / 'page'})
        else:
            window.register_batch_output(source, job / 'page')
        if mode == 'mid_failure':
            raise RuntimeError('second page failed')
        window._finalize_batch_report()
        if mode != 'missing_quit':
            self.quit()
        return int(mode == 'qt_error')

class Window:
    image_ctrl = SimpleNamespace(update_processing_summary=lambda *args: {})
    batch_report_ctrl = SimpleNamespace(_current_batch_report={})
    threadpool = SimpleNamespace(activeThreadCount=lambda: int(mode == 'worker'))

    def _start_batch_process_for_paths(self, paths):
        return mode != 'refused'

    def register_batch_output(self, image_path, output_path):
        return mode != 'unsaved'

    def _finalize_batch_report(self):
        folder = job / 'logs/app/runs'
        folder.mkdir(parents=True)
        if mode != 'missing_report':
            report = dict(run_id='c' * 32 if mode == 'wrong_report' else rid,
                          terminal_status='completed', report_status='completed', cleanup_status='completed')
            if mode.startswith('audit_'):
                from modules.utils.run_report import build_run_report
                row = dict(image_path=source, output_path=str(job / 'page'), source_unit_index=0,
                           output_status='measured', quality_status='completed',
                           source_unit_mapping_status='observed', source_units=[
                               dict(source_unit_id='speech', status='translated', output_unit_ids=['out'])])
                report = build_run_report(
                    **report, telemetry=None, total_wall_sec=1, page_outcomes=[row],
                    processing_status='completed',
                    output_summary=dict(input_count=1, output_count=1, fallbacks=[], missing=[]))
            (folder / ('run_demo_' + rid + '.json')).write_text(json.dumps(report))
        return dict(terminal_status='cancelled' if mode.startswith('cancel') else 'completed',
                    report_status='failed' if mode == 'report_failed' else 'completed',
                    cleanup_status='completed')

    def shutdown(self):
        if mode in ('hang', 'cancel_hang'):
            time.sleep(2)
        if mode == 'orphan':
            code = '''
import os, sys, time
from pathlib import Path
job = Path(sys.argv[1])
(job / 'ready').write_text(str(os.getpid()))
deadline = time.monotonic() + 5
while not (job / 'release').exists() and time.monotonic() < deadline:
    time.sleep(.01)
(job / 'ended').write_text(str(os.getpid()))
'''
            subprocess.Popen([sys.executable, '-B', '-I', '-c', code, str(job)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 3
            while not (job / 'ready').exists() and time.monotonic() < deadline:
                time.sleep(.01)
            assert (job / 'ready').exists()

def _main(args):
    global window, job, mode, source, rid
    source = json.loads(Path(args.input_manifest).read_text())["page_paths"][0]
    job = Path(os.environ['CT_VALIDATION_OUTPUT_DIR']) / 'jobs' / json.loads(
        Path(args.input_manifest).read_text())['job']
    assert job.is_dir()
    mode = Path(args.settings_manifest).read_text()
    if mode == 'second_fails' and len(list(job.parent.iterdir())) == 2:
        mode = 'code1'
    _install_isolated_qsettings()
    app = sys.modules['PySide6'].QtWidgets.QApplication()
    window = Window()
    rid = 'd' * 32 if mode == 'same_report' else uuid.uuid4().hex
    window.batch_report_ctrl._current_batch_report['run_report_id'] = rid
    app.exec()
    window.shutdown()
    if mode == 'forced':
        os._exit(0)
    return int(mode == 'code1' or mode.startswith('cancel'))
"""

def synthetic_audit(mode, roster, reports, sha, root, *, run_id):
    assert Path(roster["pages"][0]["image_path"]).read_text() == "source"
    assert Path(roster["pages"][0]["output_path"]).read_text() == "saved"
    directory = root / run_id
    directory.mkdir()
    if mode == "missing_audit":
        return
    if mode == "replay":
        prior = list(root.parent.parent.glob("*/audits/*/audit.json"))
        if prior:
            run_id = prior[0].parent.name
    data = dict(schema_version=1, candidate_sha=sha, run_id=run_id,
                storage="passed", quality="passed", issues=[], report_ids=[reports[0]["run_id"]])
    if mode == "bad_sha":
        data["candidate_sha"] = "b" * 40
    if mode == "invalid":
        data["schema_version"] = True
    if mode == "quality":
        data["quality"] = "unassessed"
        data["issues"] = [dict(area="quality", code="semantic_review", status="unassessed")]
    if mode == "storage":
        data["storage"] = "failed"
    if mode == "bad_quality":
        data["quality"] = "failed"
    if mode == "stale_report":
        data["report_ids"] = ["a" * 32]
    runner.write(directory / "audit.json", data)


class RestartTests(unittest.TestCase):
    def chain(self, mode="normal", snapshots=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = self.root = Path(temp.name)
        hangs = mode in ("hang", "cancel_hang")
        args = argparse.Namespace(
            candidate_sha="a" * 40, driver=root / "driver.py",
            input_manifest=root / "manifest.json", settings_manifest=root / "settings",
            timeout=1 if hangs else 5, grace=0 if hangs else 1,
        )
        args.driver.write_text(DRIVER, encoding="utf-8")
        args.settings_manifest.write_text(mode, encoding="utf-8")
        source = root / "a"
        manifest = dict(expected_pages=1, page_paths=[str(source)])
        if mode.startswith("audit_"):
            from PIL import Image
            from scripts.audit_batch_outputs import audit

            Image.new("RGB", (4, 4), "white").save(source, format="PNG")
            page = dict(image_path=str(source), required_unit_ids=["speech"])
            if mode == "audit_resume":
                page["completed_sha256"] = "0" * 64
            manifest["pages"] = [page]
        else:
            source.write_text("source")

            def audit(*a, **kw):
                return synthetic_audit(mode, *a, **kw)

        original = source.read_bytes()
        runner.write(args.input_manifest, manifest)
        with (patch.dict(os.environ, CT_VALIDATION_OUTPUT_DIR=str(root)),
              patch.object(runner, "check_candidate"),
              patch.object(runner, "resources", side_effect=snapshots, return_value={"free": True})):
            result = runner.supervise(args, root, audit)
        self.assertEqual(source.read_bytes(), original)
        self.assertEqual(result, runner.read(root / "batch-restart" / "summary.json"))
        return result

    def test_two_sequential_processes(self):
        result = self.chain()
        first, second = result["runs"]
        self.assertEqual(result["status"], "passed", result)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertLessEqual(first["observed_ns"], second["launched_ns"])
        for row in result["runs"]:
            self.assertTrue(row["started"] and row["tree_empty"])
            self.assertTrue(row["snapshots_match"])
            self.assertTrue(row["resources_returned"])
            self.assertEqual(row["saved"], 1)
            self.assertEqual(row["exit_code"], 0)
            self.assertEqual(row["quality"], "passed")

    def test_no_restart_on_incomplete_or_failed_exit(self):
        for mode in ("missing_quit", "qt_error", "worker", "forced", "code1",
                     "report_failed", "unsaved", "refused"):
            with self.subTest(mode=mode):
                result = self.chain(mode)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(result["operational"], "failed")
                self.assertEqual(len(result["runs"]), 1)
                self.assertNotIn("storage", result["runs"][0])

    def test_preserves_cancelled_and_failed_work(self):
        for mode, expected in (("cancel", "cancelled"), ("mid_failure", "failed")):
            with self.subTest(mode=mode):
                result = self.chain(mode)
                self.assertEqual(result["status"], expected)
                row, = result["runs"]
                self.assertNotEqual(row["exit_code"], 0)
                self.assertTrue(row["tree_empty"])
                self.assertTrue(row["snapshots_match"])
                self.assertTrue(row["resources_returned"])
                self.assertFalse(row["natural_exit"])
                job = self.root / "jobs" / row["run_id"]
                self.assertEqual((job / "resume").read_text(), "checkpoint")
                self.assertEqual((job / "page").read_text(), "saved")

    def test_hang_after_save_is_not_success(self):
        for mode, terminal, status in (("hang", "completed", "timed_out"),
                                       ("cancel_hang", "cancelled", "cancelled")):
            with self.subTest(mode=mode):
                result = self.chain(mode)
                # Let the synthetic child exit itself before removing its fixture.
                self.addCleanup(time.sleep, 2)
                row, = result["runs"]
                self.assertEqual(row["saved"], 1)
                self.assertEqual(row["terminal"], terminal)
                self.assertEqual(result["status"], status)
                self.assertTrue(row["timed_out"])
                self.assertNotIn("exit_code", row)
                self.assertFalse(row["tree_empty"])
                self.assertTrue(row["snapshots_match"])
                self.assertFalse(row["resources_returned"])
                self.assertFalse(row["natural_exit"])
                job = self.root / "jobs" / row["run_id"]
                self.assertEqual((job / "resume").read_text(), "checkpoint")
                self.assertEqual((job / "page").read_text(), "saved")

    def test_resource_return_requires_complete_exit_evidence(self):
        for evidence in (dict(tree_empty=True), dict(exit_code=0),
                         dict(exit_code=0, tree_empty=True, timed_out=True)):
            with self.subTest(evidence=evidence), patch.object(
                runner, "launch", side_effect=lambda argv, run, timeout, record: record.update(evidence)
            ):
                row, = self.chain()["runs"]
                self.assertTrue(row["snapshots_match"])
                self.assertFalse(row["resources_returned"])
                self.assertEqual(row["status"], "timed_out" if evidence.get("timed_out") else "failed")

    def test_descendant_outlives_app(self):
        row, = self.chain("orphan")["runs"]
        # The actual descendant must still respond after the parent exited.
        # A redirector killing it on exit would invalidate the observation.
        job = self.root / "jobs" / row["run_id"]
        self.assertFalse((job / "ended").exists())
        (job / "release").touch()
        deadline = time.monotonic() + 3
        while not (job / "ended").exists() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual((job / "ready").read_text(), (job / "ended").read_text())
        self.assertEqual(row["exit_code"], 0)
        self.assertFalse(row["tree_empty"])
        self.assertTrue(row["snapshots_match"])
        self.assertFalse(row["resources_returned"])
        self.assertEqual(row["status"], "failed")

    def test_failed_second_run_or_replayed_verdict(self):
        for mode in ("second_fails", "replay", "same_report"):
            with self.subTest(mode=mode):
                result = self.chain(mode)
                self.assertEqual(result["status"], "failed")
                self.assertEqual([r["status"] for r in result["runs"]], ["passed", "failed"])

    def test_reject_unbound_or_incomplete_checks(self):
        for mode in ("bad_sha", "invalid", "bad_quality", "storage", "missing_audit",
                     "missing_report", "wrong_report", "stale_report"):
            with self.subTest(mode=mode):
                result = self.chain(mode)
                self.assertEqual(result["status"], "failed")
                self.assertEqual(len(result["runs"]), 1)

    def test_unassessed_quality_allows_restart_only(self):
        result = self.chain("quality")
        self.assertTrue(result["restart_confirmed"])
        self.assertEqual(result["operational"], "passed")
        self.assertEqual(result["status"], "unassessed")
        self.assertEqual(result["d2"], "unassessed")
        self.assertEqual(len(result["runs"]), 2)
        for row in result["runs"]:
            self.assertTrue(row["natural_exit"])
            self.assertEqual(row["storage"], "passed")

    def test_stage_batched_image_summary(self):
        self.assertEqual(self.chain("stage")["status"], "passed")

    def test_app_reports_with_output_audit(self):
        result = self.chain("audit_translation")
        self.assertEqual(result["operational"], "passed", result)
        self.assertEqual(result["status"], "unassessed")
        self.assertEqual(len(result["runs"]), 2)
        for row in result["runs"]:
            uid = row["run_id"]
            verdict = runner.read(self.root / "jobs" / uid / "audits" / uid / "audit.json")
            self.assertEqual(verdict["run_id"], uid)
            self.assertNotEqual(row["report_id"], uid)
            self.assertEqual(verdict["report_ids"], [row["report_id"]])
            self.assertEqual([i["code"] for i in verdict["issues"]], ["semantic_review"])
            self.assertEqual(row["storage"], "passed")
            self.assertTrue(row["natural_exit"])

    def test_output_audit_rejects_changed_completed_page(self):
        result = self.chain("audit_resume")
        self.assertEqual(result["operational"], "failed")
        row, = result["runs"]
        self.assertEqual(row["storage"], "failed", row)
        uid = row["run_id"]
        verdict = runner.read(self.root / "jobs" / uid / "audits" / uid / "audit.json")
        self.assertIn("completed_sha256_mismatch", [i["code"] for i in verdict["issues"]])

    def test_busy_or_changed_external_resources(self):
        row, = self.chain(snapshots=[{"free": False}])["runs"]
        self.assertNotIn("pid", row)
        row, = self.chain(snapshots=[{"free": True, "containers": ["external"]},
                                     {"free": True, "containers": []}])["runs"]
        self.assertEqual(row["exit_code"], 0)
        self.assertTrue(row["tree_empty"])
        self.assertFalse(row["snapshots_match"])
        self.assertFalse(row["resources_returned"])
        self.assertEqual(row["status"], "failed")

    def test_read_only_probes(self):
        for containers, gpu, free in (("a external", "", True), ("a gemma-local-server", "", False),
                                      ("b comic-translate-router-test", "", False), ("", "123", False)):
            with patch.object(runner, "command", side_effect=[containers, gpu]) as probe:
                self.assertEqual(runner.resources()["free"], free)
                self.assertEqual(probe.call_args_list[0].args[:2], ("docker", "ps"))
                self.assertEqual(probe.call_args_list[1].args[0], "nvidia-smi")

    def test_candidate_must_be_clean_and_pinned(self):
        for sha, dirty in (("b" * 40, ""), ("a" * 40, " M script.py")):
            with patch.object(runner, "command", side_effect=[sha, dirty]), self.assertRaises(ValueError):
                runner.check_candidate("a" * 40)


if __name__ == "__main__":
    unittest.main()
