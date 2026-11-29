from __future__ import annotations

import os
import time
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets  # noqa: E402

from controller import ComicTranslate  # noqa: E402
from app.controllers.open_workspace import (  # noqa: E402
    OpenWorkspaceCoordinator,
    PreparedWorkspace,
)
from app.controllers.task_runner import TaskRunnerController  # noqa: E402


def _app() -> QtWidgets.QApplication:
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _FakeMain(QtCore.QObject):
    """Minimal stand-in for the controller surface the task runner touches."""

    def __init__(self) -> None:
        super().__init__()
        self.threadpool = QtCore.QThreadPool()
        self.threadpool.setMaxThreadCount(2)
        self.current_worker = None
        self._batch_active = False
        self._batch_cancel_requested = False


class _FailingThreadPool(QtCore.QThreadPool):
    def __init__(self, fail_on_attempt: int) -> None:
        super().__init__()
        self.fail_on_attempt = fail_on_attempt
        self.start_attempts = 0

    def start(self, runnable, priority: int = 0) -> None:
        self.start_attempts += 1
        if self.start_attempts == self.fail_on_attempt:
            raise RuntimeError("synthetic threadpool submission failure")
        super().start(runnable, priority)


class _FakeOverlay(QtCore.QObject):
    close_requested = QtCore.Signal()

    def __init__(self) -> None:
        super().__init__()
        self.visible = False
        self.hide_count = 0

    def start(self, _message: str) -> None:
        self.visible = True

    def update_progress(self, _event: dict) -> None:
        pass

    def hide(self) -> None:
        self.visible = False
        self.hide_count += 1


class _FakeWorkspaceMain(_FakeMain):
    def __init__(self) -> None:
        super().__init__()
        self.open_workspace_overlay = _FakeOverlay()
        self.navigation_enabled = True
        self.runtime_editing_locked = False
        self.runner = TaskRunnerController(self)

    def _set_project_navigation_enabled(self, enabled: bool) -> None:
        self.navigation_enabled = enabled

    def set_runtime_editing_locked(self, locked: bool) -> None:
        self.runtime_editing_locked = locked

    def _update_runtime_surface_geometry(self) -> None:
        pass

    def tr(self, text: str) -> str:
        return text

    def run_threaded_with_progress(self, *args, **kwargs) -> None:
        self.runner.run_threaded_with_progress(*args, **kwargs)


class TaskRunnerQueueRecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = _app()
        self.main = _FakeMain()
        self.runner = TaskRunnerController(self.main)

    def _drain(self, predicate, timeout_ms: int = 4000, main=None) -> bool:
        deadline = QtCore.QElapsedTimer()
        deadline.start()
        threadpool = (main or self.main).threadpool
        while deadline.elapsed() < timeout_ms:
            self.app.processEvents()
            threadpool.waitForDone(20)
            self.app.processEvents()
            if predicate():
                return True
        return False

    def test_first_submission_failure_runs_error_finished_and_successor_once(self) -> None:
        pool = _FailingThreadPool(fail_on_attempt=1)
        self.main.threadpool = pool
        executed: list[str] = []
        errors = []
        finished: list[str] = []

        self.runner.run_threaded(
            lambda: executed.append("failed"),
            error_callback=errors.append,
            finished_callback=lambda: finished.append("failed"),
        )
        self.runner.run_threaded(lambda: executed.append("successor"))

        self.assertTrue(
            self._drain(lambda: "successor" in executed and not self.runner.is_processing_queue),
            "queue did not recover after the first submission failed",
        )
        self.assertEqual(executed, ["successor"])
        self.assertEqual(len(errors), 1)
        self.assertIs(errors[0][0], RuntimeError)
        self.assertEqual(finished, ["failed"])
        self.assertEqual(pool.start_attempts, 2)
        self.assertIsNone(self.main.current_worker)
        self.assertIsNone(self.runner._current_operation)

    def test_busy_queue_recovers_after_later_submission_failure(self) -> None:
        pool = _FailingThreadPool(fail_on_attempt=2)
        self.main.threadpool = pool
        first_started = Event()
        release_first = Event()
        executed: list[str] = []
        errors = []
        finished: list[str] = []

        self.runner.run_threaded(
            lambda: (first_started.set(), release_first.wait()),
        )
        try:
            self.assertTrue(self._drain(first_started.is_set), "leading operation never started")
            self.runner.run_threaded(
                lambda: executed.append("failed"),
                error_callback=errors.append,
                finished_callback=lambda: finished.append("failed"),
            )
            self.runner.run_threaded(lambda: executed.append("successor"))
        finally:
            release_first.set()

        self.assertTrue(
            self._drain(lambda: "successor" in executed and not self.runner.is_processing_queue),
            "busy queue did not recover after a later submission failed",
        )
        self.assertEqual(executed, ["successor"])
        self.assertEqual(len(errors), 1)
        self.assertIs(errors[0][0], RuntimeError)
        self.assertEqual(finished, ["failed"])
        self.assertEqual(pool.start_attempts, 3)
        self.assertIsNone(self.main.current_worker)
        self.assertIsNone(self.runner._current_operation)

    def test_immediate_submission_failure_reaches_archive_owner(self) -> None:
        self.main.threadpool = _FailingThreadPool(fail_on_attempt=1)

        with self.assertRaisesRegex(RuntimeError, "threadpool submission failure"):
            self.runner.run_threaded_immediate(lambda: None)

        self.assertIsNone(self.main.current_worker)
        self.assertFalse(self.runner.is_processing_queue)
        self.assertIsNone(self.runner._current_operation)

    def test_queued_operation_runs_after_a_raising_finished_callback(self) -> None:
        """A failing finished callback must not wedge the queue for every later task."""

        done: list[str] = []

        def boom() -> None:
            raise RuntimeError("finished callback failed")

        self.runner.run_threaded(lambda: done.append("first"), None, None, boom)
        self.assertTrue(self._drain(lambda: "first" in done), "first task never ran")

        self.runner.run_threaded(lambda: done.append("second"), None, None, None)
        self.assertTrue(
            self._drain(lambda: "second" in done),
            "queue stayed blocked after a finished callback raised",
        )
        self.assertTrue(
            self._drain(lambda: not self.runner.is_processing_queue),
            "runner never returned to idle after draining the queue",
        )

    def test_clearing_the_queue_releases_the_processing_flag(self) -> None:
        """clear_operation_queue must not leave the runner permanently busy."""

        self.runner.is_processing_queue = True
        self.runner.operation_queue.append({"callback": lambda: None})
        self.runner.clear_operation_queue()
        self.assertEqual(len(self.runner.operation_queue), 0)
        self.assertFalse(self.runner.is_processing_queue)

    def test_controller_forwards_opted_in_discard_callback(self) -> None:
        task_runner = Mock()
        main = SimpleNamespace(task_runner_ctrl=task_runner)
        callback = Mock()
        progress_callback = Mock()
        result_callback = Mock()
        error_callback = Mock()
        finished_callback = Mock()
        discarded_callback = Mock()

        ComicTranslate.run_threaded_with_progress(
            main,
            callback,
            progress_callback,
            result_callback,
            error_callback,
            finished_callback,
            _discarded_callback=discarded_callback,
        )

        task_runner.run_threaded_with_progress.assert_called_once_with(
            callback,
            progress_callback,
            result_callback,
            error_callback,
            finished_callback,
            _discarded_callback=discarded_callback,
        )

    def test_controller_forwards_regular_discard_callback(self) -> None:
        task_runner = Mock()
        main = SimpleNamespace(task_runner_ctrl=task_runner)
        callback = Mock()
        result_callback = Mock()
        error_callback = Mock()
        finished_callback = Mock()
        discarded_callback = Mock()

        ComicTranslate.run_threaded(
            main,
            callback,
            result_callback,
            error_callback,
            finished_callback,
            _discarded_callback=discarded_callback,
        )

        task_runner.run_threaded.assert_called_once_with(
            callback,
            result_callback,
            error_callback,
            finished_callback,
            _discarded_callback=discarded_callback,
        )

    def test_regular_queued_operation_invokes_discard_callback_when_cleared(self) -> None:
        first_started = Event()
        release_first = Event()
        executed = []
        discarded = []

        self.runner.run_threaded(
            lambda: (first_started.set(), release_first.wait())
        )
        try:
            self.assertTrue(self._drain(first_started.is_set), "leading operation never started")
            self.runner.run_threaded(
                lambda: executed.append("queued"),
                _discarded_callback=lambda: discarded.append("discarded"),
            )
            self.assertEqual(len(self.runner.operation_queue), 1)

            self.runner.clear_operation_queue()

            self.assertEqual(discarded, ["discarded"])
            self.assertEqual(executed, [])
        finally:
            release_first.set()

        self.assertTrue(
            self._drain(lambda: not self.runner.is_processing_queue),
            "runner stayed busy after discarding a regular queued operation",
        )

    def test_targeted_cancel_discards_only_the_matching_operation(self) -> None:
        first_started = Event()
        release_first = Event()
        other_started = Event()
        discarded = []

        self.runner.run_threaded(
            lambda: (first_started.set(), release_first.wait())
        )
        try:
            self.assertTrue(self._drain(first_started.is_set), "leading operation never started")
            current_worker = self.main.current_worker
            target = lambda: self.fail("cancelled queued operation started")
            self.runner.run_threaded(
                target,
                _discarded_callback=lambda: discarded.append("target"),
            )
            self.runner.run_threaded(lambda: other_started.set())

            self.assertTrue(self.runner.cancel_operation(target))
            self.assertEqual(discarded, ["target"])
            self.assertIs(self.main.current_worker, current_worker)
            self.assertFalse(current_worker.is_cancelled)
            self.assertEqual(len(self.runner.operation_queue), 1)
        finally:
            release_first.set()

        self.assertTrue(
            self._drain(lambda: other_started.is_set() and not self.runner.is_processing_queue),
            "unmatched queued operation was not preserved",
        )

    def test_operation_queued_after_a_cleared_queue_still_runs(self) -> None:
        """The rerender path queues work; a stale busy flag must not strand it."""

        done: list[str] = []
        self.runner.is_processing_queue = True
        self.runner.clear_operation_queue()
        self.runner.run_threaded(lambda: done.append("rerender"), None, None, None)
        self.assertTrue(
            self._drain(lambda: "rerender" in done),
            "operation queued after clear_operation_queue never started",
        )

    def test_cancelled_operation_cannot_advance_the_replacement_queue(self) -> None:
        old_started = Event()
        release_old = Event()
        old_finished = Event()
        new_started = Event()
        release_new = Event()
        third_started = Event()

        def old_task() -> None:
            old_started.set()
            release_old.wait()

        def new_task() -> None:
            new_started.set()
            release_new.wait()

        try:
            self.runner.run_threaded(old_task, finished_callback=old_finished.set)
            self.assertTrue(self._drain(old_started.is_set), "old task never started")

            self.runner.cancel_current_task()
            self.runner.run_threaded(new_task)
            self.runner.run_threaded(lambda: third_started.set())
            self.assertTrue(self._drain(new_started.is_set), "new task never started")
            self.assertEqual(len(self.runner.operation_queue), 1)
            new_worker = self.main.current_worker

            release_old.set()
            self.assertTrue(self._drain(old_finished.is_set), "old finish callback was lost")
            self.assertFalse(
                self._drain(third_started.is_set, timeout_ms=150),
                "old task advanced the replacement queue while its owner was running",
            )
            self.assertIs(self.main.current_worker, new_worker)
        finally:
            release_old.set()
            release_new.set()

        self.assertTrue(
            self._drain(lambda: third_started.is_set() and not self.runner.is_processing_queue),
            "replacement queue did not drain after its owner finished",
        )

    def test_posted_terminal_callback_cannot_advance_a_replacement_queue(self) -> None:
        old_finished = Event()
        new_started = Event()
        release_new = Event()
        third_started = Event()

        self.runner.run_threaded(lambda: None, finished_callback=old_finished.set)
        self.assertTrue(
            self.main.threadpool.waitForDone(4000), "old task did not finish in the pool"
        )
        self.assertFalse(old_finished.is_set())

        try:
            self.runner.cancel_current_task()
            self.runner.run_threaded(lambda: (new_started.set(), release_new.wait()))
            self.runner.run_threaded(lambda: third_started.set())
            self.assertTrue(self._drain(new_started.is_set), "new task never started")
            new_worker = self.main.current_worker

            self.assertTrue(self._drain(old_finished.is_set), "posted old finish callback was lost")
            self.assertFalse(
                self._drain(third_started.is_set, timeout_ms=150),
                "a terminal callback posted before cancellation advanced the replacement queue",
            )
            self.assertIs(self.main.current_worker, new_worker)
        finally:
            release_new.set()

        self.assertTrue(
            self._drain(lambda: third_started.is_set() and not self.runner.is_processing_queue),
            "replacement queue did not drain after its owner finished",
        )

    def test_posted_dequeue_callback_cannot_change_replacement_owner_state(self) -> None:
        new_started = Event()
        release_new = Event()
        third_started = Event()
        replacement_started = Event()

        def replace_queue() -> None:
            self.runner.cancel_current_task()
            self.runner.run_threaded(lambda: (new_started.set(), release_new.wait()))
            self.runner.run_threaded(lambda: third_started.set())
            replacement_started.set()

        def old_finished() -> None:
            QtCore.QTimer.singleShot(0, self.main, replace_queue)

        self.runner.run_threaded(lambda: None, finished_callback=old_finished)

        try:
            self.assertTrue(
                self._drain(replacement_started.is_set), "replacement queue never started"
            )
            self.assertTrue(self._drain(new_started.is_set), "new task never started")
            self.assertFalse(
                self._drain(third_started.is_set, timeout_ms=150),
                "an already-posted dequeue callback advanced the replacement queue",
            )
            self.assertTrue(self.runner.is_processing_queue)
        finally:
            release_new.set()

        self.assertTrue(
            self._drain(lambda: third_started.is_set() and not self.runner.is_processing_queue),
            "replacement queue did not drain after its owner finished",
        )

    def test_error_callback_failure_still_advances_the_queue(self) -> None:
        done: list[str] = []

        def failing_task() -> None:
            raise ValueError("task failed")

        def bad_error_callback(_error) -> None:
            raise RuntimeError("error callback failed")

        self.runner.run_threaded(failing_task, None, bad_error_callback, None)
        self.assertTrue(self._drain(lambda: not self.runner.is_processing_queue))

        self.runner.run_threaded(lambda: done.append("after"), None, None, None)
        self.assertTrue(
            self._drain(lambda: "after" in done),
            "queue stayed blocked after an error callback raised",
        )

    def test_error_handoff_waits_for_the_successor_to_finish(self) -> None:
        error_calls: list[tuple] = []
        finished_calls: list[str] = []
        started: list[str] = []
        successor_started = Event()
        release_successor = Event()
        third_started = Event()

        def failing_task() -> None:
            raise ValueError("task failed")

        def blocking_successor() -> None:
            started.append("successor")
            successor_started.set()
            release_successor.wait()

        def third_task() -> None:
            started.append("third")
            third_started.set()

        try:
            self.runner.run_threaded(
                failing_task,
                None,
                error_calls.append,
                lambda: finished_calls.append("finished"),
            )
            self.runner.run_threaded(blocking_successor)
            self.runner.run_threaded(third_task)

            callbacks_delivered = self._drain(
                lambda: successor_started.is_set()
                and error_calls
                and finished_calls
            )
            third_started_before_release = third_started.is_set()
        finally:
            release_successor.set()

        self.assertTrue(callbacks_delivered, "error or finished callback was not delivered")
        self.assertTrue(
            self._drain(
                lambda: third_started.is_set() and not self.runner.is_processing_queue
            ),
            "queue did not finish after the successor was released",
        )
        self.assertEqual(started, ["successor", "third"])
        self.assertFalse(third_started_before_release)

    def test_progress_worker_delivers_events_and_result_on_ui_thread(self) -> None:
        progress: list[dict] = []
        results: list[str] = []

        def worker(report_progress):
            report_progress({"stage": "index", "current": 1, "total": 2})
            report_progress({"stage": "decode", "current": 2, "total": 2})
            return "ready"

        self.runner.run_threaded_with_progress(
            worker,
            progress.append,
            results.append,
        )
        self.assertTrue(self._drain(lambda: results == ["ready"]))
        self.assertEqual([event["stage"] for event in progress], ["index", "decode"])

    def test_posted_result_is_disposed_when_cancellation_replaces_queue(self) -> None:
        commits: list[object] = []
        main = _FakeWorkspaceMain()
        workspace = OpenWorkspaceCoordinator(main)
        started = Event()
        release = Event()
        result_emitted = Event()
        file_handler = Mock()
        prepared = PreparedWorkspace(file_handler, [], None)

        def prepare(_report_progress):
            started.set()
            release.wait()
            return prepared

        workspace.run(message="Opening", prepare=prepare, commit=commits.append)
        try:
            self.assertTrue(started.wait(4), "workspace preparation never started")
            main.current_worker.signals.result.connect(
                lambda _result: result_emitted.set(),
                QtCore.Qt.ConnectionType.DirectConnection,
            )
            release.set()
            self.assertTrue(result_emitted.wait(4), "worker result was never emitted")
            main.runner.cancel_current_task()
            self.assertTrue(main.threadpool.waitForDone(4000), "workspace worker did not finish")
            self.assertTrue(
                self._drain(lambda: not workspace.active, main=main),
                "cancelled workspace did not release its lifecycle lock",
            )
            self.assertEqual(commits, [])
            file_handler.cleanup.assert_called_once_with()
            self.assertEqual(main.open_workspace_overlay.hide_count, 1)
            self.assertTrue(main.navigation_enabled)
            self.assertFalse(main.runtime_editing_locked)
        finally:
            release.set()
            main.threadpool.waitForDone(4000)

    def test_cancel_after_manual_translation_result_emission_keeps_replacement_page(self) -> None:
        from app.controllers.manual_workflow import ManualWorkflowController
        import app.controllers.manual_workflow as manual_workflow

        started = Event()
        release = Event()
        result_emitted = Event()
        main = self.main
        old_page, replacement_page, selected_page = (
            "synthetic-old-page",
            "synthetic-replacement-page",
            "synthetic-selected-page",
        )
        old_blocks = [SimpleNamespace(translation="old")]
        replacement_blocks = [SimpleNamespace(translation="replacement")]
        main.image_files = [old_page, replacement_page, selected_page]
        main.curr_img_idx = 0
        main.webtoon_mode = False
        main.image_states = {
            old_page: {"blk_list": old_blocks, "target_lang": "synthetic-target"},
            replacement_page: {"blk_list": replacement_blocks},
            selected_page: {"blk_list": [SimpleNamespace(translation="selected")], "target_lang": "synthetic-target"},
        }
        main.image_data = {old_page: object(), selected_page: object()}
        main.blk_list = old_blocks.copy()
        main.image_ctrl = Mock()
        main.pipeline = SimpleNamespace(cache_manager=object())
        main.loading = Mock()
        main.disable_hbutton_group = Mock()
        main.s_combo = SimpleNamespace(currentText=lambda: "synthetic-source")
        main.t_combo = SimpleNamespace(currentText=lambda: "synthetic-target")
        main.settings_page = SimpleNamespace(
            get_llm_settings=lambda: {"extra_context": ""},
            get_tool_selection=lambda _name: "synthetic-translator",
            get_translation_result_dictionary_rules=lambda: [],
            ui=SimpleNamespace(uppercase_checkbox=SimpleNamespace(isChecked=lambda: False)),
        )
        main.get_selected_page_paths = lambda: [old_page, selected_page]
        main.mark_project_dirty = Mock()
        main.default_error_handler = Mock()
        main.run_threaded = self.runner.run_threaded
        main.image_viewer = SimpleNamespace(text_items=[])

        controller = ManualWorkflowController(main)
        finish_translation = Mock()
        controller.finish_ocr_translate = finish_translation

        class _FakeTranslator:
            def __init__(self, *_args, **_kwargs) -> None:
                self.project_glossary = []
                self.engine = SimpleNamespace()

            def translate_with_cache_manager(self, blocks, *_args, **_kwargs):
                started.set()
                if not release.wait(4):
                    raise TimeoutError("synthetic translation gate was not released")
                return blocks.copy(), "synthetic-cache"

        try:
            with (
                patch.object(manual_workflow, "is_there_text", return_value=True),
                patch.object(manual_workflow, "validate_translator", return_value=True),
                patch.object(manual_workflow, "Translator", _FakeTranslator),
                patch.object(manual_workflow, "apply_translation_result_dictionary"),
                patch.object(manual_workflow, "set_upper_case"),
                patch.object(manual_workflow.Messages, "show_busy", return_value="synthetic-busy"),
                patch.object(manual_workflow.Messages, "close_busy") as close_busy,
            ):
                controller.translate_image()
                self.assertTrue(started.wait(4), "manual translation worker never started")
                main.curr_img_idx = 1
                main.blk_list = replacement_blocks.copy()
                main.current_worker.signals.result.connect(
                    lambda _result: result_emitted.set(),
                    QtCore.Qt.ConnectionType.DirectConnection,
                )
                release.set()
                self.assertTrue(result_emitted.wait(4), "manual result was never emitted")

                self.runner.cancel_current_task()
                self.assertTrue(main.threadpool.waitForDone(4000), "manual worker did not finish")
                self.assertTrue(
                    self._drain(lambda: close_busy.call_count == 1),
                    "manual terminal cleanup did not run",
                )

                self.assertEqual(main.blk_list, replacement_blocks)
                self.assertIs(main.image_states[old_page]["blk_list"], old_blocks)
                main.image_ctrl.update_processing_summary.assert_not_called()
                main.image_ctrl.mark_processing_stage.assert_not_called()
                main.mark_project_dirty.assert_not_called()
                close_busy.assert_called_once_with("synthetic-busy")
                finish_translation.assert_called_once_with(False)
                self.assertIsNone(main.current_worker)
        finally:
            release.set()
            main.threadpool.waitForDone(4000)

    def test_cancel_before_prepare_returns_cleans_retained_workspace_once(self) -> None:
        commits: list[object] = []
        main = _FakeWorkspaceMain()
        workspace = OpenWorkspaceCoordinator(main)
        started = Event()
        release = Event()
        result_emitted = Event()
        file_handler = Mock()
        prepared = PreparedWorkspace(file_handler, [], None)

        def prepare(_report_progress):
            started.set()
            release.wait()
            return prepared

        workspace.run(message="Opening", prepare=prepare, commit=commits.append)
        try:
            self.assertTrue(started.wait(4), "workspace preparation never started")
            main.current_worker.signals.result.connect(
                lambda _result: result_emitted.set(),
                QtCore.Qt.ConnectionType.DirectConnection,
            )
            main.runner.cancel_current_task()
            release.set()
            self.assertTrue(main.threadpool.waitForDone(4000), "workspace worker did not finish")
            self.assertFalse(result_emitted.is_set())
            self.assertTrue(
                self._drain(lambda: not workspace.active, main=main),
                "cancelled workspace did not release its lifecycle lock",
            )
            self.assertEqual(commits, [])
            file_handler.cleanup.assert_called_once_with()
            self.assertEqual(main.open_workspace_overlay.hide_count, 1)
            self.assertTrue(main.navigation_enabled)
            self.assertFalse(main.runtime_editing_locked)
        finally:
            release.set()
            main.threadpool.waitForDone(4000)

    def test_pending_workspace_is_settled_when_queue_is_cleared(self) -> None:
        main = _FakeWorkspaceMain()
        workspace = OpenWorkspaceCoordinator(main)
        first_started = Event()
        release_first = Event()
        first_finished = Event()
        prepare_called = Event()

        def first_task() -> None:
            first_started.set()
            release_first.wait()

        def prepare(_report_progress):
            prepare_called.set()
            return object()

        main.runner.run_threaded(first_task, finished_callback=first_finished.set)
        try:
            self.assertTrue(first_started.wait(4), "leading operation never started")
            workspace.run(
                message="Opening",
                prepare=prepare,
                commit=lambda _result: None,
            )
            self.assertTrue(workspace.active)
            self.assertFalse(main.navigation_enabled)
            self.assertTrue(main.runtime_editing_locked)
            self.assertEqual(len(main.runner.operation_queue), 1)

            main.runner.cancel_current_task()
            self.assertFalse(workspace.active)
            self.assertTrue(main.navigation_enabled)
            self.assertFalse(main.runtime_editing_locked)
            self.assertFalse(main.open_workspace_overlay.visible)
            self.assertEqual(main.open_workspace_overlay.hide_count, 1)

            release_first.set()
            self.assertTrue(main.threadpool.waitForDone(4000), "leading operation did not finish")
            self.assertTrue(
                self._drain(first_finished.is_set, main=main),
                "leading operation lost its finished callback",
            )
            self.assertFalse(prepare_called.is_set())
        finally:
            release_first.set()
            main.threadpool.waitForDone(4000)

    def test_successful_workspace_publication_completes_and_unlocks(self) -> None:
        commits: list[object] = []
        main = _FakeWorkspaceMain()
        workspace = OpenWorkspaceCoordinator(main)
        file_handler = Mock()
        prepared = PreparedWorkspace(file_handler, [], None)

        workspace.run(
            message="Opening",
            prepare=lambda _report_progress: prepared,
            commit=commits.append,
        )
        self.assertTrue(
            self._drain(lambda: not workspace.active, main=main),
            "successful workspace did not complete",
        )
        self.assertEqual(commits, [prepared])
        file_handler.cleanup.assert_not_called()
        self.assertEqual(main.open_workspace_overlay.hide_count, 1)
        self.assertTrue(main.navigation_enabled)
        self.assertFalse(main.runtime_editing_locked)
        self.assertFalse(main.open_workspace_overlay.visible)

    def test_posted_progress_is_discarded_after_queue_replacement(self) -> None:
        progress: list[dict] = []
        started = Event()
        release = Event()
        progress_emitted = Event()
        replacement_started = Event()

        def worker(report_progress):
            started.set()
            release.wait()
            report_progress({"stage": "stale"})
            release.wait()

        try:
            self.runner.run_threaded_with_progress(worker, progress.append)
            self.assertTrue(started.wait(4), "progress worker never started")
            self.main.current_worker.signals.progress.connect(
                lambda _event: progress_emitted.set(),
                QtCore.Qt.ConnectionType.DirectConnection,
            )
            release.set()
            self.assertTrue(progress_emitted.wait(4), "worker progress was never emitted")

            self.runner.cancel_current_task()
            self.runner.run_threaded(lambda: replacement_started.set())
            self.assertTrue(
                self._drain(replacement_started.is_set), "replacement operation never ran"
            )
            self.assertEqual(progress, [])
        finally:
            release.set()

    def test_immediate_result_still_publishes_after_queue_generation_changes(self) -> None:
        results: list[str] = []

        self.runner.run_threaded_immediate(lambda: "immediate", results.append)
        self.assertTrue(
            self.main.threadpool.waitForDone(4000), "immediate operation did not finish"
        )
        self.runner.clear_operation_queue()
        self.assertTrue(self._drain(lambda: results == ["immediate"]))

    def test_late_error_callback_still_runs_after_cancellation(self) -> None:
        errors: list[tuple] = []

        def fail() -> None:
            raise ValueError("expected failure")

        self.runner.run_threaded(fail, error_callback=errors.append)
        self.assertTrue(self.main.threadpool.waitForDone(4000), "error worker did not finish")
        self.runner.cancel_current_task()
        self.assertTrue(self._drain(lambda: len(errors) == 1), "error cleanup callback was lost")
        self.assertIs(errors[0][0], ValueError)

    def test_progress_worker_does_not_block_the_qt_event_loop(self) -> None:
        ticks: list[str] = []
        results: list[str] = []

        def worker(report_progress):
            report_progress({"stage": "index"})
            time.sleep(0.15)
            return "ready"

        timer = QtCore.QTimer(self.main)
        timer.setInterval(10)
        timer.timeout.connect(lambda: ticks.append("tick"))
        timer.start()
        self.runner.run_threaded_with_progress(worker, lambda _event: None, results.append)
        self.assertTrue(self._drain(lambda: results == ["ready"]))
        timer.stop()
        self.assertGreater(len(ticks), 0)


if __name__ == "__main__":
    unittest.main()
