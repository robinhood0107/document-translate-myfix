from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import validation_artifact_harness as harness
from scripts.completion_evidence import Check, CompletionGate, Review


class CompletionEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        archive = Path(temp.name).resolve() / "archive"
        for name, value in (("default_archive_root", archive), ("_is_ignored_by_git", True),
                            ("_git_value", "f" * 40)):
            self.enterContext(patch.object(harness, name, return_value=value))
        self.tasks = [
            dict(id="first", state="running", task="task", dispatch="dispatch",
                 base="a" * 40, needs=[], resources=["slot"]),
            dict(id="next", state="pending", needs=["first"], resources=["slot"]),
            dict(id="approval", state="blocked", needs=["first"], resources=[], reason="manual"),
        ]
        self.notice = dict(type="worker_done", outcome="succeeded", task_id="task",
                           dispatch_id="dispatch", sha="b" * 40)
        self.head = "c" * 40
        self.review = Review("task", "dispatch", "a" * 40, self.run_check("b" * 40),
                             self.run_check(self.head), True, True)
        self.select = Mock(side_effect=lambda queue: ["next"] if queue[0]["state"] == "done" else [])
        self.gate = CompletionGate(self.select)

    def run_check(self, sha, *, status="completed", exit_code=0, child_exit=0,
                  start=None, end=None, omit=False):
        run = harness.ManagedArtifactRun.create(category="80-pr-governance", family="feature-check")
        command = ("python", "-B", "worker_check.py", sha, "test")
        snapshot = dict(sha=sha, tree="d" * 40, dirty=False)
        worker = dict(start=dict(snapshot, **(start or {})), end=dict(snapshot, **(end or {})),
                      exit=child_exit)
        if not omit:
            (run.artifact_root / "worker.json").write_text(json.dumps(worker), encoding="utf-8")
        metadata = dict(command=command, exit_code=exit_code)
        if status == "failed":
            run.fail("test", metadata=metadata)
        elif status == "cancelled":
            run.cancel(metadata=metadata)
        elif status == "completed":
            run.complete(metadata=metadata)
        if status != "running":
            self.assertEqual(run.verify(), [])
        return Check(run.run_root, sha, command)

    def propose(self, **changes):
        return self.gate.propose(self.tasks, self.notice, replace(self.review, **changes), self.head)

    def test_proposal_is_read_only_and_replay_safe(self):
        original = deepcopy(self.tasks)
        proposal = self.propose()
        self.assertEqual(proposal.ready, ("next",))
        self.assertEqual(self.tasks, original)
        projected = self.select.call_args.args[0]
        self.assertEqual(projected[0], dict(original[0], state="done", evidence=proposal.evidence))
        self.assertEqual(projected[1:], original[1:])
        for check in (self.review.worker, self.review.integration):
            self.assertIn(check.root.name, proposal.evidence)
            self.assertIn(check.sha, proposal.evidence)
            self.assertNotIn(str(check.root), proposal.evidence)
        self.assertIsNone(self.propose())
        self.gate = CompletionGate(self.select)
        self.tasks = projected
        self.assertIsNone(self.propose())
        self.assertEqual(self.select.call_count, 2)

    def test_notice_cannot_supply_review_or_change_pins(self):
        for field, value in (("type", "status"), ("outcome", "failed"), ("outcome", "cancelled"),
                             ("dispatch_id", "old"), ("task_id", "other"), ("sha", "f" * 40)):
            with self.subTest(field=field, value=value), patch.dict(self.notice, {field: value}):
                self.assertIsNone(self.propose())
        for changes in (dict(diff_reviewed=False), dict(diff_included=False),
                        dict(base="d" * 40), dict(integration=self.review.worker),
                        dict(worker=replace(self.review.worker, command=("other",)))):
            self.assertIsNone(self.propose(**changes))
        self.head = "e" * 40
        self.assertIsNone(self.propose())
        self.select.assert_not_called()

    def test_only_unique_running_dispatch_is_eligible(self):
        for changes in (dict(state="blocked"), dict(state="pending"), dict(dispatch="old"),
                        dict(task="other"), dict(evidence="previous run")):
            with patch.dict(self.tasks[0], changes):
                self.assertIsNone(self.propose())
        self.tasks.append(dict(self.tasks[0], id="copy"))
        self.assertIsNone(self.propose())
        self.select.assert_not_called()

    def test_intact_failures_and_bad_snapshots_do_not_release_work(self):
        for role in ("worker", "integration"):
            for changes in (
                dict(status="failed"), dict(status="cancelled"), dict(status="running"),
                dict(exit_code=1), dict(exit_code=None), dict(child_exit=1), dict(child_exit=False),
                dict(omit=True), dict(start={"dirty": True}), dict(end={"dirty": True}),
                dict(start={"dirty": True}, end={"dirty": True}), dict(end={"tree": "e" * 40}),
                dict(start={"sha": "f" * 40}, end={"sha": "f" * 40}),
            ):
                with self.subTest(role=role, changes=changes):
                    check = self.run_check(getattr(self.review, role).sha, **changes)
                    self.assertIsNone(self.propose(**{role: check}))
        self.select.assert_not_called()
        self.assertIsNotNone(self.propose())

    def test_tampered_or_incomplete_run_is_rejected(self):
        root = self.review.worker.root
        manifest = root / harness.MANIFEST_FILE_NAME
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for changes in (dict(schema_version=1), dict(archive={}), dict(metadata={}),
                        dict(entries=None)):
            manifest.write_text(json.dumps(dict(data, **changes)), encoding="utf-8")
            self.assertIsNone(self.propose())
        manifest.write_text(json.dumps(data), encoding="utf-8")
        worker = root / harness.ARTIFACT_DIRECTORY_NAME / "worker.json"
        worker.write_text(worker.read_text(encoding="utf-8") + " ", encoding="utf-8")
        self.assertIsNone(self.propose())
        self.select.assert_not_called()

    def test_queue_conflict_cannot_be_hidden_by_completion(self):
        self.select.side_effect = ValueError("resource already in use")
        with self.assertRaisesRegex(ValueError, "resource"):
            self.propose()
        self.assertEqual(self.tasks[0]["state"], "running")
        self.select.side_effect = None
        self.select.return_value = []
        self.assertEqual(self.propose().ready, ())
