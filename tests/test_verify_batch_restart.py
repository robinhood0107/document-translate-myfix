"""Model-free process tests for the short-batch restart supervisor."""

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
import time
import unittest
from contextlib import nullcontext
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


EXTERNAL = "a" * 64 + " external"
REPLACEMENT = "b" * 64 + " external"
DESKTOP = dict(pid=42, created_filetime=123456789, path=r"C:\Desktop\Shell.exe", type="C+G", used_memory="N/A")
IDLE = dict(schema_version=1, driver_model="WDDM", gpu_uuid="GPU-12345678-abcd-1234-5678-123456789abc",
            memory_used_mib=1200, utilization_percent=5, processes=[DESKTOP])
XML = f"""<nvidia_smi_log><gpu><uuid>{IDLE['gpu_uuid']}</uuid>
<driver_model><current_dm>WDDM</current_dm></driver_model>
<fb_memory_usage><used>1200 MiB</used></fb_memory_usage>
<utilization><gpu_util>5 %</gpu_util></utilization>
<processes><process_info><pid>42</pid><type>C+G</type>
<process_name>{DESKTOP['path']}</process_name><used_memory>N/A</used_memory>
</process_info></processes></gpu></nvidia_smi_log>"""


class DesktopTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "requires Windows process handles")
    def test_windows_identity_is_stable(self):
        identity = runner.windows_identity(os.getpid())
        self.assertEqual(identity["pid"], os.getpid())
        self.assertTrue(Path(identity["path"]).is_absolute())
        self.assertGreater(identity["created_filetime"], 0)
        self.assertEqual(identity, runner.windows_identity(os.getpid()))

    def test_explicit_pin_and_strict_private_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "idle.json"
            args = argparse.Namespace(idle_baseline=path, idle_baseline_sha256=None)
            runner.write(path, IDLE)
            with self.assertRaises(ValueError):
                runner.idle_baseline(args)
            args.idle_baseline_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(runner.idle_baseline(args), IDLE)
            args.idle_baseline = None
            with self.assertRaises(ValueError):
                runner.idle_baseline(args)
            args.idle_baseline = path
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                runner.idle_baseline(args)
            for invalid in (dict(schema_version=True), dict(processes=[]), dict(processes=[DESKTOP] * 2),
                            dict(driver_model="TCC"), dict(processes=[dict(DESKTOP, type="C")]),
                            dict(processes=[dict(DESKTOP, used_memory=0)]),
                            dict(processes=[dict(DESKTOP, pid=True)]), dict(processes=[dict(DESKTOP, path="")]),
                            dict(processes=[dict(DESKTOP, created_filetime=None)]),
                            dict(memory_used_mib="0"), dict(utilization_percent=31), dict(gpu_uuid="")):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    runner.validate_idle(dict(IDLE, **invalid))
            path.write_text('{"schema_version":1,' + json.dumps(IDLE)[1:])
            args.idle_baseline_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError):
                runner.idle_baseline(args)

    def probe(self, xml=XML, compute="42, [N/A]", identity=DESKTOP, containers=""):
        with (patch.object(runner.sys, "platform", "win32"),
              patch.object(runner, "windows_identity", return_value=identity),
              patch.object(runner, "command", side_effect=[containers, xml, compute]) as call):
            result = runner.resources(IDLE)
            self.assertEqual(call.call_args_list[0].args[:2], ("docker", "ps"))
            self.assertEqual(call.call_args_list[1].args, ("nvidia-smi", "-q", "-x"))
            self.assertEqual(call.call_args_list[2].args[1], "--query-compute-apps=pid,used_gpu_memory")
            return result

    def test_only_reviewed_idle_identities(self):
        self.assertTrue(self.probe()["free"])
        self.assertFalse(self.probe(identity=dict(DESKTOP, created_filetime=123))["free"])
        self.assertFalse(self.probe(XML.replace("Shell", "Other"),
                                    identity=dict(DESKTOP, path=DESKTOP["path"].replace("Shell", "Other")))["free"])
        self.assertFalse(self.probe(XML.replace("42", "43"), "43, [N/A]", dict(DESKTOP, pid=43))["free"])
        self.assertFalse(self.probe(XML.replace("GPU-1", "GPU-2"))["free"])
        self.assertTrue(self.probe(XML.replace("1200", "1584").replace("5 %", "30 %"))["free"])
        self.assertFalse(self.probe(XML.replace("1200", "1585"))["free"])
        for name in ("gemma-local-server", "comic-translate-router-X", "comic-translate-gemma-cache-warm"):
            self.assertFalse(self.probe(containers="a" * 64 + " " + name)["free"])

    def test_unverified_gpu_activity_blocks(self):
        for old, new in (("WDDM", "TCC"), ("C+G", "C"), ("N/A", "1 MiB"), ("Shell", "Changed"),
                         ("5 %", "31 %"), ("5 %", "N/A"), ("42", "?"), ("1200 MiB", "N/A"),
                         ("</gpu>", "</gpu><gpu/>"), ("</gpu>", "")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.probe(XML.replace(old, new))
        for rows in ("", "42, 1", "42, 0", "42, unknown", "42, [N/A]\n43, [N/A]"):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.probe(compute=rows)
        with patch.object(runner, "windows_identity", side_effect=OSError), patch.object(
            runner.sys, "platform", "win32"
        ), patch.object(runner, "command", return_value=XML), self.assertRaises(OSError):
            runner.wddm_snapshot()


class RestartTests(unittest.TestCase):
    def chain(self, mode="normal", snapshots=None, desktop=False):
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
        if desktop:
            args.idle_baseline = root / "idle.json"
            runner.write(args.idle_baseline, IDLE)
            args.idle_baseline_sha256 = hashlib.sha256(args.idle_baseline.read_bytes()).hexdigest()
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
              nullcontext() if desktop else patch.object(
                  runner, "resources", side_effect=snapshots, return_value={"free": True}
              )):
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

    def test_pinned_desktop_allows_only_bounded_changes_between_runs(self):
        other = "b" * 64 + " service_2.demo-1"
        with (patch.object(runner, "command", side_effect=[
                  f"{EXTERNAL}\n{other}", f"{other}\n{EXTERNAL}", f"{EXTERNAL}\n{other}", f"{other}\n{EXTERNAL}"
              ]),
              patch.object(runner, "wddm_snapshot", side_effect=[
                  IDLE, dict(IDLE, memory_used_mib=1250), IDLE, dict(IDLE, utilization_percent=15)
              ])):
            result = self.chain(desktop=True)
            self.assertEqual(result["status"], "passed", result)
            self.assertIn("idle_baseline", result["pins"])
            self.assertTrue(all(row["snapshots_match"] for row in result["runs"]))
            self.assertTrue(result["runs"][1]["restart_snapshots_match"])
            self.assertEqual(result["runs"][0]["gpu_after"]["memory_used_mib"], 1250)
        with (patch.object(runner, "command", return_value=EXTERNAL),
              patch.object(runner, "wddm_snapshot", side_effect=[IDLE, dict(IDLE, memory_used_mib=2000)])):
            row, = self.chain(desktop=True)["runs"]
            self.assertFalse(row["resources_returned"])
            self.assertEqual(row["status"], "failed")

    def test_docker_identity_must_be_valid_and_unique_before_launch(self):
        for listing in ("N/A N/A", "a external", "a" * 64 + " /invalid", "a" * 64 + " bad/name",
                        "a" * 64 + " name extra", f"{EXTERNAL}\n{REPLACEMENT}",
                        f"{EXTERNAL}\n{'a' * 64} other"):
            with (self.subTest(listing=listing), patch.object(runner, "command", return_value=listing),
                  patch.object(runner, "wddm_snapshot", return_value=IDLE),
                  patch.object(runner, "launch") as launch):
                result = self.chain(desktop=True)
                launch.assert_not_called()
                self.assertEqual(result["operational"], "failed")
                self.assertFalse(result.get("restart_confirmed"))
                row, = result["runs"]
                self.assertEqual(row["error"], "ValueError")

    def test_identity_change_blocks_second_launch_and_preserves_first(self):
        for listing in (REPLACEMENT, EXTERNAL.replace("external", "renamed"), "", "N/A N/A"):
            with (self.subTest(listing=listing),
                  patch.object(runner, "command", side_effect=[EXTERNAL, EXTERNAL, listing, listing]),
                  patch.object(runner, "wddm_snapshot", return_value=IDLE),
                  patch.object(runner, "launch", wraps=runner.launch) as launch):
                result = self.chain(desktop=True)
                self.assertEqual(launch.call_count, 1)
                self.assertFalse(result.get("restart_confirmed"))
                self.assertEqual(result["operational"], "failed")
                first, blocked = result["runs"]
                self.assertEqual(first["status"], "passed")
                self.assertEqual(blocked["status"], "failed")
                self.assertNotIn("pid", blocked)
                if listing != "N/A N/A":
                    self.assertFalse(blocked["restart_snapshots_match"])
                job = self.root / "jobs" / first["run_id"]
                self.assertEqual((job / "resume").read_text(), "checkpoint")
                self.assertEqual((job / "page").read_text(), "saved")
                report, = (job / "logs/app/runs").glob("*.json")
                self.assertEqual(runner.read(report)["run_id"], first["report_id"])
                run = self.root / "batch-restart" / first["run_id"]
                self.assertEqual(runner.read(run / "result.json"), first)

    def test_gpu_change_between_batches_blocks_unpinned_restart(self):
        uuid = IDLE["gpu_uuid"]
        for changed in (uuid.replace("GPU-1", "GPU-2") + ", 5, 1200", f"{uuid}, 5, 1585"):
            with self.subTest(changed=changed):
                snapshots = []
                for metrics in [f"{uuid}, 5, 1200"] * 2 + [changed] * 2:
                    with patch.object(runner, "command", side_effect=["", "", metrics]):
                        snapshots.append(runner.resources())
                result = self.chain(snapshots=snapshots)
                first, blocked = result["runs"]
                self.assertEqual(first["status"], "passed")
                self.assertFalse(blocked["restart_snapshots_match"])
                self.assertNotIn("pid", blocked)
                self.assertEqual(result["operational"], "failed")

    def test_unavailable_post_probe_cannot_confirm_return(self):
        for mode, status in (("normal", "failed"), ("cancel", "cancelled")):
            with self.subTest(mode=mode):
                row, = self.chain(mode, snapshots=[{"free": True}, OSError()])["runs"]
                self.assertEqual(row["status"], status)
                self.assertFalse(row["snapshots_match"])
                self.assertFalse(row["resources_returned"])

    def test_read_only_probes(self):
        uuid = IDLE["gpu_uuid"]
        for containers, gpu, free in ((EXTERNAL, "", True), ("a" * 64 + " gemma-local-server", "", False),
                                      ("b" * 64 + " comic-translate-router-test", "", False), ("", "123", False)):
            with patch.object(runner, "command", side_effect=[containers, gpu, f"{uuid}, 5, 1200"]) as probe:
                self.assertEqual(runner.resources()["free"], free)
                self.assertEqual(probe.call_args_list[0].args[:2], ("docker", "ps"))
                self.assertEqual(probe.call_args_list[1].args[0], "nvidia-smi")
        with patch.object(runner, "command", side_effect=["", "", f"{uuid}, 31, 1200"]):
            self.assertFalse(runner.resources()["free"])
        with patch.object(runner, "command", side_effect=["", "", ""]), self.assertRaises(ValueError):
            runner.resources()

    def test_candidate_must_be_clean_and_pinned(self):
        for sha, dirty in (("b" * 40, ""), ("a" * 40, " M script.py")):
            with patch.object(runner, "command", side_effect=[sha, dirty]), self.assertRaises(ValueError):
                runner.check_candidate("a" * 40)


if __name__ == "__main__":
    unittest.main()
