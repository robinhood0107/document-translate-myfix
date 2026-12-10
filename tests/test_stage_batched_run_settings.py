from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QCoreApplication, QElapsedTimer, QObject, QThreadPool, Qt
from PySide6 import QtWidgets

import controller as controller_module
from controller import ComicTranslate
from app.controllers.task_runner import TaskRunnerController
from app.controllers.projects import ProjectController
from app.projects.project_types import PROJECT_KIND_SERIES
from app.projects.project_state_v2 import (
    close_cached_connection,
    load_state_from_proj_file_v2,
    save_state_to_proj_file_v2,
)
from app.ui.pipeline_status_panel import PipelineStatusPanel
from modules.ocr.factory import OCRFactory
from modules.ocr.selection import LEGACY_PAGE_WORKFLOW_MODE, STAGE_BATCHED_WORKFLOW_MODE
from modules.ocr.local_runtime import LocalOCRRuntimeManager
from modules.ocr.paddle_crop.engine import PaddleOCRVLEngine
from modules.rendering.render import TextRenderingSettings
from modules.translation.factory import TranslationFactory
from modules.translation.llm.base import BaseLLMTranslation
from modules.translation.local_runtime import LocalGemmaRuntimeManager
from modules.translation.translation_memory import TranslationMemoryStore
from modules.utils.textblock import TextBlock
from pipeline.cache_manager import CacheManager
from pipeline.main_pipeline import ComicTranslatePipeline
from pipeline.stage_batched_processor import (
    StageBatchedProcessor,
    StagePageContext,
    Translator,
    _safe_runtime_identity,
    _settings_sha256,
)


class _Settings:
    def __init__(self) -> None:
        self.tools = {
            "ocr": "PaddleOCR VL",
            "translator": "Custom Local Server(Gemma)",
            "detector": "RT-DETR-v2",
            "inpainter": "lama_large_512px",
        }
        self.workflow_mode = "stage_batched_pipeline"
        self.project_tool_selections = None
        self.use_gpu = False
        self.llm = {"extra_context": "opening context", "image_input_enabled": False}
        self.export = {"export_translated_text": True, "automatic_output_target": "images"}
        self.paddle = {
            "server_url": "http://127.0.0.1:1/v1/chat/completions",
            "max_new_tokens": 128,
            "persistent_cache_enabled": False,
            "parallel_workers": 1,
        }
        self.hunyuan = {
            "server_url": "http://127.0.0.1:1/v1",
            "max_completion_tokens": 128,
        }
        self.translation_rules = [{"keyword": "alpha", "sub": "beta"}]
        self.credentials = {
            "api_key": "private-key",
            "api_key_ocr": "ocr-secret",
            "api_key_translator": "translator-secret",
            "api_url": "https://user:password@example.invalid/v1?api_key=url-secret&deployment=stable",
            "model": "local-model",
            "region_translator": "region-a",
            "folder_id": "folder-a",
        }
        self.ui = SimpleNamespace(
            tr=lambda text: text,
            value_mappings={},
            extra_context=SimpleNamespace(setPlainText=mock.Mock()),
        )

    def get_tool_selection(self, name):
        return self.tools[name]

    def get_project_tool_selections(self):
        return self.project_tool_selections

    def normalize_project_tool_selections(self, selections):
        allowed = {
            "ocr": {"paddleocr_vl", "hunyuanocr"},
            "translator": {"Custom Local Server(Gemma)", "GPT-4.1"},
        }
        if selections is None:
            return None
        if not isinstance(selections, dict) or not set(selections) <= set(allowed):
            raise ValueError("Invalid project tool selections.")
        if any(value not in allowed[tool] for tool, value in selections.items()):
            raise ValueError("Invalid project tool selections.")
        return dict(selections) or None

    def set_project_tool_selections(self, selections):
        self.project_tool_selections = self.normalize_project_tool_selections(selections)

    def set_project_tool_selection_editor_enabled(self, _enabled):
        return None

    def get_workflow_mode(self):
        return self.workflow_mode

    def is_gpu_enabled(self):
        return self.use_gpu

    def get_hd_strategy_settings(self):
        return {"strategy": "Original", "developer_performance_mode": True}

    def get_mask_refiner_settings(self):
        return {"mask_refiner": "ctd", "mask_inpaint_mode": "default"}

    def get_inpainter_runtime_settings(self, _key=None):
        return {"backend": "torch", "device": "cpu", "inpaint_size": 512, "precision": "fp32"}

    def get_ocr_generic_settings(self):
        return {"crop_padding_ratio": 0.05}

    def get_llm_settings(self):
        return self.llm

    def get_translation_memory_settings(self):
        return {"persistent_cache_enabled": False, "result_cache_limit": 20}

    def get_project_checkpoint_settings(self):
        return {"enabled": False}

    def get_ocr_result_dictionary_rules(self):
        return []

    def get_translation_result_dictionary_rules(self):
        return self.translation_rules

    def get_export_settings(self):
        return self.export

    def get_credentials(self, _service=""):
        if _service in {"PaddleOCR VL", "HunyuanOCR", "MangaLMM", "PaddleOCR VL Spotting"}:
            return {}
        return self.credentials

    def _normalize_service_name(self, service):
        return {
            "Custom Local Server": "Custom Local Server(Gemma)"
        }.get(service, service)

    def get_paddleocr_vl_settings(self, *, migrate=True):
        return self.paddle

    def get_hunyuan_ocr_settings(self):
        return self.hunyuan

    def get_mangalmm_ocr_settings(self):
        return {"server_url": "http://127.0.0.1:1/v1", "max_completion_tokens": 128}

    def get_gemma_local_server_settings(self, *, migrate=True):
        return {"model": "local-model", "chunk_size": 32, "request_mode": "chat"}

    def get_text_rendering_settings(self):
        return {"font_family": "Example Font", "upper_case": False}


class StageBatchedRunSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_stage_gemma_ensure_guard_restores_only_its_scoped_callback(self) -> None:
        processor = object.__new__(StageBatchedProcessor)
        original = mock.Mock()
        identity_provider = mock.Mock()
        request_lease_factory = mock.Mock()
        run_ensure = mock.Mock()
        metrics = {"verified_skip_count": 0, "fallback_ensure_count": 0}
        engine = SimpleNamespace(
            _runtime_ensure_callback=original,
            _runtime_identity_provider=identity_provider,
            _runtime_inference_lease_factory=request_lease_factory,
        )

        def set_runtime_ensure_callback(callback):
            engine._runtime_ensure_callback = callback

        engine.set_runtime_ensure_callback = set_runtime_ensure_callback
        runtime_manager = SimpleNamespace(
            stage_run_runtime_ensure=mock.Mock(
                return_value=(run_ensure, metrics)
            )
        )
        arbiter = object()
        progress = mock.Mock()
        processor._stage_gemma_runtime_ensure_originals = []
        processor._stage_gemma_runtime_ensure_metrics = {}
        processor._runtime_resource_arbiter = mock.Mock(return_value=arbiter)
        processor._runtime_progress_callback = mock.Mock(return_value=progress)
        processor._prewarm_cancel_checker = mock.Mock(return_value=False)
        settings_page = object()

        processor._install_stage_gemma_runtime_guard(
            {1: SimpleNamespace(engine=engine)},
            settings_page,
            runtime_manager,
        )

        self.assertIs(engine._runtime_ensure_callback, run_ensure)
        self.assertIs(engine._runtime_identity_provider, identity_provider)
        self.assertIs(
            engine._runtime_inference_lease_factory,
            request_lease_factory,
        )
        runtime_manager.stage_run_runtime_ensure.assert_called_once_with(
            settings_page,
            resource_arbiter=arbiter,
            runtime_service="gemma",
            cancel_checker=processor._prewarm_cancel_checker,
            progress_callback=progress,
        )

        processor._restore_stage_gemma_runtime_ensure_callbacks()

        self.assertIs(engine._runtime_ensure_callback, original)
        self.assertIs(engine._runtime_identity_provider, identity_provider)
        self.assertIs(
            engine._runtime_inference_lease_factory,
            request_lease_factory,
        )

    def _main(self, settings: _Settings):
        states = {
            "synthetic-page-a": {"source_lang": "Japanese", "target_lang": "Korean"},
            "synthetic-page-b": {"source_lang": "Chinese", "target_lang": "Korean"},
        }
        main = SimpleNamespace(
            settings_page=settings,
            image_files=["synthetic-page-a"],
            image_states=states,
            s_combo=SimpleNamespace(currentText=lambda: "French"),
            t_combo=SimpleNamespace(currentText=lambda: "English"),
            lang_mapping={
                "French": "French",
                "English": "English",
                "Japanese": "Japanese",
                "Chinese": "Chinese",
                "Korean": "Korean",
            },
            project_glossary=[{"source": "term-a", "translation": "term-b"}],
            file_handler=SimpleNamespace(
                preflight_for_processing=lambda _paths, **_kwargs: 0,
                image_resource_plan=lambda: None,
                archive_info=None,
            ),
            image_ctrl=SimpleNamespace(
                ensure_page_state=lambda path: states.setdefault(path, {}),
            ),
            project_ctrl=None,
            batch_report_ctrl=None,
            is_current_task_cancelled=lambda: False,
            reset_automatic_output_reservations=lambda: None,
            render_settings=lambda: TextRenderingSettings(
                alignment_id=0,
                vertical_alignment_id=0,
                font_family="Example Font",
                min_font_size=8,
                max_font_size=20,
                color="#000000",
                force_font_color=False,
                smart_global_apply_all=False,
                upper_case=False,
                outline=False,
                outline_color="#ffffff",
                outline_width="1",
                bold=False,
                italic=False,
                underline=False,
                line_spacing="1",
                direction=Qt.LayoutDirection.LeftToRight,
            ),
            get_resolved_export_settings=lambda: dict(settings.export),
        )
        main.image_ctrl.ensure_page_state = lambda path: states.setdefault(
            path,
            {"source_lang": main.s_combo.currentText(), "target_lang": main.t_combo.currentText()},
        )
        return main, states

    def _batch_controller_harness(self):
        settings = _Settings()
        main, states = self._main(settings)
        controller = ComicTranslate.__new__(ComicTranslate)
        controller.__dict__.update(vars(main))
        controller.image_files = ["synthetic-page-a", "synthetic-page-b"]
        controller.image_ctrl = SimpleNamespace(
            ensure_page_state=lambda path: states.setdefault(path, {}),
            clear_page_skip_errors_for_paths=mock.Mock(),
        )
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = controller
        processor._stage_run_lock = threading.Lock()
        processor._stage_run_lock_token = None
        processor._batch_process_owned = mock.Mock(return_value=None)
        controller.pipeline = SimpleNamespace(
            stage_batched_processor=processor,
            batch_processor=mock.Mock(),
        )
        controller.webtoon_mode = False
        controller._is_shutting_down = False
        controller._batch_active = False
        controller._batch_cancel_requested = False
        controller._batch_pause_requested = False
        controller._batch_failed = False
        controller._current_batch_run_type = None
        controller._active_batch_callback_token = None
        controller._active_stage_run_processor = None
        controller._active_stage_run_token = None
        controller._active_stage_export_settings = None
        controller.selected_batch = []
        controller._memlogger = None
        controller.manual_radio = SimpleNamespace(isChecked=lambda: False)
        controller.automatic_radio = SimpleNamespace(setChecked=mock.Mock())
        controller.translate_button = SimpleNamespace(setEnabled=mock.Mock())
        controller.cancel_button = SimpleNamespace(setEnabled=mock.Mock())
        controller.save_as_project_button = SimpleNamespace(setEnabled=mock.Mock())
        controller.webtoon_toggle = SimpleNamespace(setEnabled=mock.Mock())
        controller.progress_bar = SimpleNamespace(setVisible=mock.Mock())
        controller.pipeline_status_panel = SimpleNamespace(
            set_series_queue_pause_visible=mock.Mock()
        )
        controller._set_project_navigation_enabled = mock.Mock()
        controller.set_runtime_editing_locked = mock.Mock()
        controller._show_automatic_progress_dialog = mock.Mock()
        controller._start_batch_report = mock.Mock()
        controller._finish_batch_process_ui = mock.Mock()
        refresh_active = []
        controller.batch_report_ctrl = SimpleNamespace(
            refresh_action_buttons=lambda: refresh_active.append(
                controller._batch_active
            )
        )
        controller.series_ctrl = SimpleNamespace(on_batch_process_finished=mock.Mock())
        return controller, processor, states, refresh_active

    def test_archive_progress_blocks_status_cancel_and_next_run_recovers(self):
        app = QtWidgets.QApplication.instance()
        host = QtWidgets.QWidget()
        host.show()
        panel = PipelineStatusPanel(host)
        self.addCleanup(panel.deleteLater)
        self.addCleanup(host.deleteLater)
        controller, _processor, _states, _refresh_active = self._batch_controller_harness()
        controller.pipeline_status_panel = panel
        controller._automatic_progress_tracker = SimpleNamespace(enrich=lambda event: dict(event))
        controller.runtime_progress_update = SimpleNamespace(
            emit=lambda event: ComicTranslate.on_runtime_progress_update(controller, event)
        )
        controller._ensure_automatic_progress_dialog = lambda: panel
        controller._follow_runtime_page = mock.Mock()
        controller._log_runtime_progress = mock.Mock()
        controller.progress_bar = SimpleNamespace(
            setVisible=mock.Mock(),
            setRange=mock.Mock(),
            setValue=mock.Mock(),
            setFormat=mock.Mock(),
        )
        controller.task_runner_ctrl = TaskRunnerController(controller)
        controller.current_worker = None
        controller.loading = SimpleNamespace(setVisible=mock.Mock())
        controller.set_pipeline_overlay_active = mock.Mock()
        controller.tr = lambda text: text
        archive_calls = []
        controller.run_threaded_immediate = lambda worker, on_result, on_error, on_finished: archive_calls.append(
            {
                "worker": worker,
                "on_result": on_result,
                "on_error": on_error,
                "on_finished": on_finished,
            }
        )
        controller._finish_batch_process_ui = mock.Mock()
        controller._batch_active = True
        controller._active_batch_callback_token = None
        controller._active_batch_operation_callback = None
        controller._batch_archive_finalizing = False
        panel.cancel_requested.connect(
            lambda: ComicTranslate._on_automatic_progress_cancel(controller)
        )

        ComicTranslate.on_runtime_progress_update(
            controller,
            {
                "phase": "pipeline",
                "service": "batch",
                "status": "running",
                "step_key": "translation",
                "message": "synthetic batch running",
            },
        )
        self.assertTrue(panel.cancel_button.isEnabled())
        panel._on_cancel_clicked()
        ComicTranslate._start_batch_archive_finalization(
            controller,
            completed_batch_paths=[],
            total_images=0,
            processing_status="completed",
            export_settings={},
        )

        self.assertTrue(panel.cancel_button.isHidden())
        self.assertFalse(panel.cancel_button.isEnabled())
        ComicTranslate._on_automatic_progress_cancel(controller)
        self.assertEqual(panel._current_state, "running")
        self.assertFalse(controller._batch_cancel_requested)
        ComicTranslate.cancel_current_task(controller)
        self.assertFalse(controller._batch_cancel_requested)
        self.assertFalse(controller._batch_pause_requested)

        archive = archive_calls[0]
        archive["on_result"](archive["worker"]())
        archive["on_finished"]()
        self.assertFalse(controller._batch_archive_finalizing)
        self.assertFalse(controller._batch_active)

        next_operation = lambda: None
        cancel_operation = mock.Mock(return_value=True)
        controller.task_runner_ctrl = SimpleNamespace(
            cancel_operation=cancel_operation,
            cancel_current_task=mock.Mock(),
        )
        controller._batch_active = True
        controller._active_batch_callback_token = object()
        controller._active_batch_operation_callback = next_operation
        panel.prepare_for_new_run()
        ComicTranslate.on_runtime_progress_update(
            controller,
            {
                "phase": "pipeline",
                "service": "batch",
                "status": "running",
                "step_key": "translation",
                "message": "synthetic next batch running",
            },
        )
        app.processEvents()
        self.assertFalse(controller._batch_cancel_requested)
        cancel_operation.assert_not_called()
        self.assertEqual(panel._current_state, "running")
        self.assertTrue(panel.cancel_button.isVisible())
        self.assertTrue(panel.cancel_button.isEnabled())
        panel.cancel_button.click()
        app.processEvents()
        self.assertTrue(controller._batch_cancel_requested)
        cancel_operation.assert_called_once_with(next_operation)
        self.assertEqual(panel._current_state, "cancelling")

    def test_controller_reservation_returns_after_real_runner_submission_failure(self):
        app = QtWidgets.QApplication.instance()
        controller, processor, _states, _refresh_active = self._batch_controller_harness()

        class FailingPool(QThreadPool):
            def __init__(self):
                super().__init__()
                self.start_attempts = 0

            def start(self, runnable, priority: int = 0) -> None:
                self.start_attempts += 1
                if self.start_attempts == 1:
                    raise RuntimeError("synthetic threadpool submission failure")
                super().start(runnable, priority)

        class QueueHost(QObject):
            def __init__(self):
                super().__init__()
                self.threadpool = FailingPool()
                self.current_worker = None
                self._batch_active = False
                self._batch_cancel_requested = False

        host = QueueHost()
        runner = TaskRunnerController(host)
        controller.task_runner_ctrl = runner
        controller.run_threaded = lambda *args, **kwargs: runner.run_threaded(*args, **kwargs)

        def settle_error(error_tuple):
            controller._batch_failed = True
            controller._last_batch_failure_detail = str(error_tuple[1])

        controller.default_error_handler = settle_error
        successor_runs = []

        with mock.patch("controller.prepare_debug_artifact_run", return_value=None):
            self.assertTrue(
                controller._start_batch_process_for_paths(
                    ["synthetic-page-a"],
                    run_type="batch",
                )
            )

        self.assertTrue(controller._batch_active)
        self.assertTrue(processor._stage_run_lock.locked())
        runner.run_threaded(lambda: successor_runs.append("ran"))

        timer = QElapsedTimer()
        timer.start()
        while timer.elapsed() < 4000:
            app.processEvents()
            host.threadpool.waitForDone(20)
            app.processEvents()
            if successor_runs and not runner.is_processing_queue:
                break

        self.assertEqual(successor_runs, ["ran"])
        self.assertFalse(controller._batch_active)
        self.assertFalse(processor._stage_run_lock.locked())
        self.assertIsNone(controller._active_batch_callback_token)
        self.assertIsNone(host.current_worker)
        self.assertIsNone(runner._current_operation)

    def test_pending_controller_batch_discard_releases_only_its_reservation(self):
        controller, processor, states, refresh_active = self._batch_controller_harness()
        discarded_callbacks = []

        def queue_operation(*_args, _discarded_callback=None, **_kwargs):
            discarded_callbacks.append(_discarded_callback)

        controller.run_threaded = queue_operation
        with mock.patch("controller.prepare_debug_artifact_run", return_value=None):
            self.assertTrue(
                controller._start_batch_process_for_paths(
                    ["synthetic-page-a"],
                    run_type="batch",
                )
            )
            first_token = controller._active_batch_callback_token
            first_discarded = discarded_callbacks[-1]
            self.assertTrue(processor._stage_run_lock.locked())
            first_discarded()

            self.assertFalse(controller._batch_active)
            self.assertIsNone(controller._active_batch_callback_token)
            self.assertFalse(processor._stage_run_lock.locked())
            controller._finish_batch_process_ui.assert_called_once()
            first_finish = controller._finish_batch_process_ui.call_args.kwargs
            self.assertTrue(first_finish["was_cancelled"])
            self.assertEqual(first_finish["completed_batch_paths"], [])
            self.assertFalse(refresh_active[-1])

            controller._finish_batch_process_ui.reset_mock()
            self.assertTrue(
                controller._start_batch_process_for_paths(
                    ["synthetic-page-a"],
                    run_type="batch",
                )
            )
            second_token = controller._active_batch_callback_token
            self.assertIsNot(second_token, first_token)
            self.assertTrue(processor._stage_run_lock.locked())
            page_b_state = dict(states["synthetic-page-b"])
            first_discarded()
            self.assertIs(controller._active_batch_callback_token, second_token)
            self.assertTrue(controller._batch_active)
            self.assertTrue(processor._stage_run_lock.locked())
            self.assertEqual(states["synthetic-page-b"], page_b_state)

            discarded_callbacks[-1]()
            self.assertFalse(controller._batch_active)
            self.assertIsNone(controller._active_batch_callback_token)
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertTrue(controller._finish_batch_process_ui.call_args.kwargs["was_cancelled"])

    def test_queued_controller_batch_cancel_preserves_other_task_and_allows_restart(self):
        app = QCoreApplication.instance() or QCoreApplication([])
        controller, processor, _states, refresh_active = self._batch_controller_harness()

        class QueueHost(QObject):
            def __init__(self):
                super().__init__()
                self.threadpool = QThreadPool()
                self.threadpool.setMaxThreadCount(1)
                self.current_worker = None
                self._batch_active = False
                self._batch_cancel_requested = False

        host = QueueHost()
        runner = TaskRunnerController(host)
        controller.task_runner_ctrl = runner
        controller.pipeline = ComicTranslatePipeline.__new__(ComicTranslatePipeline)
        controller.pipeline.main_page = controller
        controller.pipeline.stage_batched_processor = processor
        controller.pipeline.batch_processor = mock.Mock()
        first_started = threading.Event()
        release_first = threading.Event()
        next_started = threading.Event()

        def first_operation():
            first_started.set()
            release_first.wait(timeout=5)

        def drain(predicate, timeout_ms=5000):
            timer = QElapsedTimer()
            timer.start()
            while timer.elapsed() < timeout_ms:
                app.processEvents()
                host.threadpool.waitForDone(20)
                app.processEvents()
                if predicate():
                    return True
            return False

        try:
            runner.run_threaded(first_operation)
            self.assertTrue(drain(first_started.is_set), "leading TaskRunner work never started")
            leading_worker = host.current_worker
            with mock.patch("controller.prepare_debug_artifact_run", return_value=None):
                self.assertTrue(
                    controller._start_batch_process_for_paths(
                        ["synthetic-page-a"],
                        run_type="batch",
                    )
                )
            runner.run_threaded(lambda: next_started.set())
            self.assertEqual(len(runner.operation_queue), 2)
            controller.cancel_current_task()

            self.assertFalse(leading_worker.is_cancelled)
            self.assertEqual(len(runner.operation_queue), 1)
            self.assertTrue(next_started.is_set() is False)
            self.assertFalse(controller._batch_active)
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertTrue(controller._finish_batch_process_ui.call_args.kwargs["was_cancelled"])
            self.assertFalse(refresh_active[-1])

            controller._finish_batch_process_ui.reset_mock()
            with mock.patch("controller.prepare_debug_artifact_run", return_value=None):
                self.assertTrue(
                    controller._start_batch_process_for_paths(
                        ["synthetic-page-a"],
                        run_type="series_queue",
                    )
                )
            self.assertTrue(controller.request_current_batch_pause())
            self.assertTrue(controller._finish_batch_process_ui.call_args.kwargs["was_paused"])
            self.assertFalse(controller._finish_batch_process_ui.call_args.kwargs["was_cancelled"])
            self.assertFalse(controller._batch_active)
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertEqual(len(runner.operation_queue), 1)
            self.assertFalse(leading_worker.is_cancelled)

            release_first.set()
            self.assertTrue(
                drain(lambda: next_started.is_set() and not runner.is_processing_queue),
                "unrelated queued operation did not survive the batch cancellation",
            )

            controller._finish_batch_process_ui.reset_mock()
            with mock.patch("controller.prepare_debug_artifact_run", return_value=None):
                self.assertTrue(
                    controller._start_batch_process_for_paths(
                        ["synthetic-page-a"],
                        run_type="batch",
                    )
                )
            self.assertTrue(
                drain(
                    lambda: not controller._batch_active
                    and not processor._stage_run_lock.locked()
                ),
                "a new batch could not start after the discarded batch settled",
            )
        finally:
            release_first.set()
            host.threadpool.waitForDone(5000)

    def test_controller_batch_start_exception_finishes_and_releases_owner(self):
        controller, processor, _states, refresh_active = self._batch_controller_harness()
        controller.run_threaded = mock.Mock(
            side_effect=RuntimeError("synthetic queue submission failure")
        )

        with mock.patch("controller.prepare_debug_artifact_run", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "queue submission failure"):
                controller._start_batch_process_for_paths(
                    ["synthetic-page-a"],
                    run_type="batch",
                )

        self.assertFalse(controller._batch_active)
        self.assertIsNone(controller._active_batch_callback_token)
        self.assertIsNone(controller._active_stage_export_settings)
        self.assertIsNone(controller._active_stage_run_token)
        self.assertFalse(processor._stage_run_lock.locked())
        finish = controller._finish_batch_process_ui.call_args.kwargs
        self.assertTrue(finish["failed"])
        self.assertEqual(finish["processing_error"]["phase"], "batch_start")
        self.assertTrue(finish["skip_model_cache_release"])
        self.assertFalse(refresh_active[-1])

    def test_batch_cancel_and_pause_target_only_the_owned_task_runner_operation(self):
        controller, _processor, _states, _refresh_active = self._batch_controller_harness()
        callback_token = object()
        operation = lambda: None
        targeted_cancel = mock.Mock(return_value=True)
        generic_cancel = mock.Mock()
        controller.task_runner_ctrl = SimpleNamespace(
            cancel_operation=targeted_cancel,
            cancel_current_task=generic_cancel,
        )
        controller._batch_active = True
        controller._active_batch_callback_token = callback_token
        controller._active_batch_operation_callback = operation

        self.assertIsNone(controller.cancel_current_task())
        targeted_cancel.assert_called_once_with(operation)
        generic_cancel.assert_not_called()
        self.assertTrue(controller._batch_cancel_requested)

        targeted_cancel.reset_mock()
        controller._batch_cancel_requested = False
        self.assertTrue(controller.request_current_batch_pause())
        targeted_cancel.assert_called_once_with(operation)
        generic_cancel.assert_not_called()
        self.assertTrue(controller._batch_pause_requested)

    def test_live_settings_path_reproduces_post_start_dispatch_drift(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        processor._run_settings_snapshot = None
        page = StagePageContext(
            image_path="synthetic-page-a",
            image_name="synthetic-page-a",
            source_lang="Japanese",
            target_lang="Korean",
        )

        before = processor._ensure_stage_policy([page])
        settings.tools["ocr"] = "HunyuanOCR"
        after = processor._ensure_stage_policy([page])

        self.assertEqual(before["primary_ocr_engine"], "PaddleOCR VL")
        self.assertEqual(after["primary_ocr_engine"], "HunyuanOCR")

    def test_overlapping_stage_run_is_rejected(self):
        processor = object.__new__(StageBatchedProcessor)
        processor._stage_run_lock = threading.Lock()
        processor.main_page = SimpleNamespace(image_files=["synthetic-page-a"])
        capture_started = threading.Event()
        release_capture = threading.Event()
        first_errors = []

        def blocking_capture(_paths):
            capture_started.set()
            self.assertTrue(release_capture.wait(timeout=5))
            raise RuntimeError("capture barrier released")

        processor.can_capture_execution_settings = lambda: True
        processor.capture_execution_settings = blocking_capture

        def first_run():
            try:
                processor.reserve_execution_settings(["synthetic-page-a"])
            except RuntimeError as exc:
                first_errors.append(str(exc))

        first = threading.Thread(target=first_run)
        first.start()
        self.assertTrue(capture_started.wait(timeout=5))
        with self.assertRaisesRegex(RuntimeError, "already active"):
            processor.batch_process([])
        release_capture.set()
        first.join(timeout=5)

        self.assertFalse(first.is_alive())
        self.assertEqual(first_errors, ["capture barrier released"])
        self.assertTrue(processor._stage_run_lock.acquire(blocking=False))
        processor._stage_run_lock.release()

    def test_controller_owned_reservation_rejects_direct_stage_reentry(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        processor._stage_run_lock = threading.Lock()
        processor._stage_run_lock_token = None
        processor._batch_process_owned = mock.Mock(return_value=None)
        paths = ["synthetic-page-a"]
        snapshot, token = processor.reserve_execution_settings(paths)

        try:
            processor.batch_process(
                paths,
                execution_settings=snapshot,
                run_lock_token=token,
            )
            self.assertTrue(
                processor._stage_run_lock.locked(),
                "worker released the controller-owned reservation before terminal callbacks",
            )

            pipeline = ComicTranslatePipeline.__new__(ComicTranslatePipeline)
            pipeline.main_page = main
            pipeline.stage_batched_processor = processor
            pipeline.batch_processor = mock.Mock()
            with self.assertRaisesRegex(RuntimeError, "already active"):
                pipeline.batch_process(paths)
            with self.assertRaisesRegex(RuntimeError, "already active"):
                processor.batch_process(paths)
            pipeline.batch_processor.batch_process.assert_not_called()
        finally:
            processor.release_execution_reservation(token)

        self.assertFalse(processor._stage_run_lock.locked())
        pipeline.batch_process(paths)
        self.assertEqual(processor._batch_process_owned.call_count, 2)

    def test_capture_owns_page_overrides_and_settings_without_reporting_raw_values(self):
        settings = _Settings()
        main, states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main

        snapshot = processor.capture_execution_settings(
            ["synthetic-page-a", "synthetic-page-b"]
        )
        settings.tools["translator"] = "changed-provider"
        settings.llm["extra_context"] = "changed context"
        settings.translation_rules[0]["sub"] = "changed"
        settings.export["export_translated_text"] = False
        main.project_glossary[0]["translation"] = "changed glossary"
        states["synthetic-page-a"]["target_lang"] = "changed language"

        self.assertEqual(snapshot.page_languages["synthetic-page-a"], ("Japanese", "Korean"))
        self.assertEqual(snapshot.page_languages["synthetic-page-b"], ("Chinese", "Korean"))
        self.assertEqual(snapshot.settings_page.get_tool_selection("translator"), "Custom Local Server(Gemma)")
        self.assertEqual(snapshot.settings_page.get_llm_settings()["extra_context"], "opening context")
        self.assertEqual(snapshot.settings_page.get_translation_result_dictionary_rules()[0]["sub"], "beta")
        self.assertEqual(
            snapshot.settings_page.get_credentials("Custom Local Server(Gemma)")["api_key"],
            "private-key",
        )
        self.assertTrue(snapshot.export_settings["export_translated_text"])
        self.assertEqual(snapshot.project_glossary[0]["translation"], "term-b")

        settings.tools["translator"] = "Custom Local Server"
        alias_snapshot = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertEqual(
            alias_snapshot.settings_page.get_gemma_local_server_settings()["request_mode"],
            "chat",
        )

        report_text = json.dumps(snapshot.to_report_dict(), ensure_ascii=False)
        for private_value in (
            "private-key", "ocr-secret", "translator-secret", "url-secret",
            "opening context", "term-a", "term-b", "local-model",
        ):
            self.assertNotIn(private_value, report_text)
        self.assertEqual(settings.llm["extra_context"], "changed context")
        snapshot.record_runtime_identity("ocr", {"revision": "runtime-revision-a"})
        with self.assertRaisesRegex(RuntimeError, "runtime identity changed"):
            snapshot.record_runtime_identity("ocr", {"revision": "runtime-revision-b"})

        processor._run_settings_snapshot = snapshot
        with self.assertRaisesRegex(RuntimeError, "single shared source language"):
            processor._ensure_stage_policy(
                [
                    StagePageContext(
                        image_path=path,
                        image_name=path,
                        source_lang=languages[0],
                        target_lang=languages[1],
                    )
                    for path, languages in snapshot.page_languages.items()
                ]
            )

    def test_project_tool_choices_override_only_the_active_batch_snapshot(self):
        settings = _Settings()
        main, _states = self._main(settings)
        main.project_file = "synthetic-project.ctpr"
        settings.tools["translator"] = "GPT-4.1"
        settings.project_tool_selections = {
            "ocr": "hunyuanocr",
            "translator": "Custom Local Server(Gemma)",
        }
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main

        snapshot, token = processor.reserve_execution_settings(["synthetic-page-a"])

        self.assertEqual(snapshot.settings_page.get_tool_selection("ocr"), "hunyuanocr")
        self.assertEqual(
            snapshot.settings_page.get_tool_selection("translator"),
            "Custom Local Server(Gemma)",
        )
        self.assertEqual(snapshot.settings_page.get_tool_selection("detector"), "RT-DETR-v2")
        self.assertEqual(
            snapshot.settings_page.get_tool_selection("inpainter"),
            "lama_large_512px",
        )
        self.assertEqual(settings.tools["translator"], "GPT-4.1")
        self.assertEqual(snapshot.report_identity["stage_configuration_sha256"].keys(), {
            "detect", "ocr", "translate", "inpaint", "render", "output",
        })

        settings.project_tool_selections = None
        main.project_file = None
        self.assertEqual(
            snapshot.settings_page.get_tool_selection("translator"),
            "Custom Local Server(Gemma)",
        )
        processor.release_execution_reservation(token)

        settings.project_tool_selections = {
            "ocr": "hunyuanocr",
            "translator": "GPT-4.1",
        }
        main.project_file = "synthetic-legacy-project.ctpr"
        settings.project_tool_selections = None
        fallback = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertEqual(
            fallback.settings_page.get_tool_selection("translator"),
            "GPT-4.1",
        )
        self.assertNotEqual(
            snapshot.report_identity["stage_configuration_sha256"]["translate"],
            fallback.report_identity["stage_configuration_sha256"]["translate"],
        )

        main.project_kind = PROJECT_KIND_SERIES
        main.series_ctrl = SimpleNamespace(is_child_project_active=lambda: False)
        settings.project_tool_selections = {
            "translator": "Custom Local Server(Gemma)"
        }
        board = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertEqual(
            board.settings_page.get_tool_selection("translator"),
            "GPT-4.1",
        )
        main.series_ctrl.is_child_project_active = lambda: True
        child = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertEqual(
            child.settings_page.get_tool_selection("translator"),
            "Custom Local Server(Gemma)",
        )

    def test_legacy_and_webtoon_batch_ingress_keep_global_tool_choices(self):
        settings = _Settings()
        settings.tools["ocr"] = "hunyuanocr"
        settings.tools["translator"] = "GPT-4.1"
        settings.workflow_mode = LEGACY_PAGE_WORKFLOW_MODE
        settings.project_tool_selections = {
            "ocr": "paddleocr_vl",
            "translator": "Custom Local Server(Gemma)",
        }
        controller, processor, _states, _refresh_active = self._batch_controller_harness()
        controller.settings_page = settings
        controller.project_file = "synthetic-project.ctpr"
        controller.project_tool_selections = dict(settings.project_tool_selections)

        routes = []
        pipeline = ComicTranslatePipeline.__new__(ComicTranslatePipeline)
        pipeline.main_page = controller
        pipeline.stage_batched_processor = processor
        pipeline.batch_processor = SimpleNamespace(
            batch_process=lambda paths: routes.append(
                ("legacy", list(paths), settings.get_tool_selection("ocr"))
            )
        )
        pipeline.webtoon_batch_processor = SimpleNamespace(
            webtoon_batch_process=lambda paths: routes.append(
                ("webtoon", list(paths), settings.get_tool_selection("ocr"))
            )
        )
        controller.pipeline = pipeline
        processor.reserve_execution_settings = mock.Mock(
            side_effect=AssertionError("inactive routes must not capture project overrides")
        )
        controller.run_threaded = lambda process, *_args, **_kwargs: process()

        with mock.patch(
            "pipeline.main_pipeline.assert_selected_windows_models_installed"
        ):
            self.assertTrue(
                controller._start_batch_process_for_paths(["synthetic-page-a"])
            )
            self.assertEqual(
                routes[-1],
                ("legacy", ["synthetic-page-a"], "hunyuanocr"),
            )
            self.assertIsNotNone(controller._active_batch_callback_token)
            controller._batch_active = False
            controller._active_batch_callback_token = None

            controller.webtoon_mode = True
            settings.workflow_mode = STAGE_BATCHED_WORKFLOW_MODE
            self.assertTrue(
                controller._start_batch_process_for_paths(["synthetic-page-a"])
            )
            self.assertEqual(
                routes[-1],
                ("webtoon", ["synthetic-page-a"], "hunyuanocr"),
            )

        processor.reserve_execution_settings.assert_not_called()
        self.assertEqual(
            settings.project_tool_selections,
            {
                "ocr": "paddleocr_vl",
                "translator": "Custom Local Server(Gemma)",
            },
        )

    def test_controller_ingress_runs_a_frozen_stage_ocr_trace(self):
        settings = _Settings()
        settings.export["resolved_automatic_output_target"] = "individual_images"
        settings.tools["ocr"] = "hunyuanocr"
        settings.tools["translator"] = "GPT-4.1"
        settings.project_tool_selections = {
            "ocr": "paddleocr_vl",
            "translator": "Custom Local Server(Gemma)",
        }
        controller = ComicTranslate.__new__(ComicTranslate)
        main, states = self._main(settings)
        controller.__dict__.update(vars(main))
        controller.project_file = "synthetic-project.ctpr"
        with tempfile.TemporaryDirectory() as temp_dir:
            image_path = str(Path(temp_dir) / "synthetic-page-a.png")
            Image.new("RGB", (16, 16), (240, 240, 240)).save(image_path)
            synthetic_image_path = image_path
            state = {
                "source_lang": "Japanese",
                "target_lang": "Korean",
                "blk_list": [],
                "viewer_state": {},
            }
            states.clear()
            states[image_path] = state
            controller.image_files = [image_path]
            controller.image_states = states
            controller.image_ctrl.ensure_page_state = lambda path: states.setdefault(
                path,
                {
                    "source_lang": "Japanese",
                    "target_lang": "Korean",
                    "blk_list": [],
                    "viewer_state": {},
                },
            )
            controller.image_ctrl.load_image = lambda _path: np.asarray(
                Image.open(synthetic_image_path).convert("RGB")
            )

            def reset_summary(path, *, run_type):
                summary = {"stage_status": {}, "run_type": run_type}
                states[path]["processing_summary"] = summary
                return summary

            def update_summary(path, values):
                states[path].setdefault("processing_summary", {}).update(values)

            def mark_stage(path, stage, status, **kwargs):
                stages = states[path].setdefault("processing_summary", {}).setdefault(
                    "stage_status", {}
                )
                stages[stage] = {"status": status, **kwargs}

            controller.image_ctrl.reset_processing_summary = reset_summary
            controller.image_ctrl.update_processing_summary = update_summary
            controller.image_ctrl.mark_processing_stage = mark_stage
            controller.image_ctrl.clear_page_skip_errors_for_paths = mock.Mock()
            controller.image_ctrl.render_state_ready = SimpleNamespace(emit=mock.Mock())
            controller.image_skipped = SimpleNamespace(emit=mock.Mock())
            controller.patches_processed = SimpleNamespace(emit=mock.Mock())
            controller.progress_update = SimpleNamespace(emit=mock.Mock())
            controller.emit_memlog = mock.Mock()
            controller.file_handler = SimpleNamespace(
                archive_info=None,
                preflight_for_processing=lambda _paths, **_kwargs: 0,
                image_resource_plan=lambda: SimpleNamespace(
                    page_count=1,
                    largest_pixels=16 * 16,
                    largest_page_peak_bytes=0,
                ),
                should_pre_materialize=lambda _paths: False,
            )
            controller.project_ctrl = None
            controller.project_file = None
            controller.project_kind = None
            controller.temp_dir = temp_dir
            controller.export_source_by_path = {}
            reports = []
            controller.batch_report_ctrl = SimpleNamespace(
                export_latest_report_for_project=lambda: None,
                import_latest_report_from_project=lambda *_args, **_kwargs: None,
                register_pipeline_run_report=lambda report: reports.append(report) or True,
                register_batch_telemetry=mock.Mock(return_value=True),
                register_preflight_warning=mock.Mock(),
                refresh_action_buttons=mock.Mock(),
            )
            controller.curr_img_idx = 0
            controller.current_history_index = {}
            controller.displayed_images = {image_path}
            controller.loaded_images = [image_path]
            controller.image_data = {}
            controller.in_memory_history = {}
            controller.image_history = {}
            controller.image_patches = {}
            controller.image_viewer = SimpleNamespace(webtoon_view_state={})
            controller.webtoon_mode = False
            controller.project_output_preferences = {}
            controller.project_tool_selections = {
                "ocr": "paddleocr_vl",
                "translator": "Custom Local Server(Gemma)",
            }
            project_path = str(Path(temp_dir) / "synthetic-project.ctpr")
            controller.project_file = project_path
            controller.project_kind = "single"
            save_state_to_proj_file_v2(controller, project_path)
            close_cached_connection(project_path)
            load_state_from_proj_file_v2(controller, project_path)
            close_cached_connection(project_path)
            states = controller.image_states
            image_path = controller.image_files[0]
            state = states[image_path]
            settings.project_tool_selections = None
            controller.image_ctrl.ensure_page_state = lambda path: states.setdefault(
                path,
                {
                    "source_lang": "Japanese",
                    "target_lang": "Korean",
                    "blk_list": [],
                    "viewer_state": {},
                },
            )
            project_controller = ProjectController.__new__(ProjectController)
            project_controller.main = controller
            project_controller.load_state_to_ui("")
            self.assertEqual(
                settings.project_tool_selections,
                {
                    "ocr": "paddleocr_vl",
                    "translator": "Custom Local Server(Gemma)",
                },
            )
            controller.is_current_task_cancelled = lambda: False
            controller.render_settings = lambda: TextRenderingSettings(
                alignment_id=0,
                vertical_alignment_id=0,
                font_family="Example Font",
                min_font_size=8,
                max_font_size=20,
                color="#000000",
                force_font_color=False,
                smart_global_apply_all=False,
                upper_case=False,
                outline=False,
                outline_color="#ffffff",
                outline_width="1",
                bold=False,
                italic=False,
                underline=False,
                line_spacing="1",
                direction=Qt.LayoutDirection.LeftToRight,
            )
            controller.get_resolved_export_settings = lambda: dict(settings.export)
            controller._batch_active = False
            controller._batch_cancel_requested = False
            controller._batch_pause_requested = False
            controller._batch_failed = False
            controller._memlogger = None
            controller._is_shutting_down = False
            controller._start_batch_report = mock.Mock()
            controller._prepare_intermediate_preview_run = mock.Mock()
            controller._set_project_navigation_enabled = mock.Mock()
            controller.set_runtime_editing_locked = mock.Mock()
            controller._show_automatic_progress_dialog = mock.Mock()
            controller._finish_batch_process_ui = mock.Mock()
            controller.reset_automatic_output_reservations = mock.Mock()
            controller.manual_radio = SimpleNamespace(isChecked=lambda: False)
            controller.automatic_radio = SimpleNamespace(setChecked=mock.Mock())
            controller.translate_button = SimpleNamespace(setEnabled=mock.Mock())
            controller.cancel_button = SimpleNamespace(setEnabled=mock.Mock())
            controller.save_as_project_button = SimpleNamespace(setEnabled=mock.Mock())
            controller.webtoon_toggle = SimpleNamespace(setEnabled=mock.Mock())
            controller.progress_bar = SimpleNamespace(setVisible=mock.Mock())
            controller.pipeline_status_panel = SimpleNamespace(
                set_series_queue_pause_visible=mock.Mock()
            )
            controller._finish_batch_process_ui = mock.Mock()
            controller._active_stage_export_settings = None
            controller.selected_batch = []
            controller._current_batch_run_type = None
            controller.webtoon_mode = False

            pipeline = ComicTranslatePipeline.__new__(ComicTranslatePipeline)
            pipeline.main_page = controller
            pipeline.batch_processor = mock.Mock()
            processor = StageBatchedProcessor(
                controller,
                CacheManager(),
                SimpleNamespace(block_detector_cache=None),
                SimpleNamespace(),
                SimpleNamespace(),
            )
            processor._benchmark_stage_ceiling = lambda: "ocr"
            pipeline.stage_batched_processor = processor
            controller.pipeline = pipeline

            captured = []
            original_reserve = processor.reserve_execution_settings

            def observe_capture(paths):
                snapshot, token = original_reserve(paths)
                captured.append(snapshot)
                return snapshot, token

            processor.reserve_execution_settings = observe_capture
            detected_with = []
            requests = []
            installed = []

            class FakeDetector:
                def __init__(self, settings_page):
                    self.settings_page = settings_page
                    self.detector = "RT-DETR-v2"
                    self.last_engine_name = "neutral-detector"
                    self.last_device = "cpu"
                    self.last_mask_details = {}

                def detect(self, image):
                    detected_with.append(
                        (
                            self.settings_page.get_tool_selection("ocr"),
                            self.settings_page.get_tool_selection("detector"),
                            image.shape,
                        )
                    )
                    return [
                        TextBlock(
                            text_bbox=np.asarray([2, 2, 12, 12], dtype=np.int32),
                            text_class="text_bubble",
                            source_lang="ja",
                            direction="horizontal",
                        )
                    ]

            class FakeOCREngine:
                def __init__(self, settings_page):
                    self.settings_page = settings_page
                    self.last_page_profile = {}

                def set_cancel_checker(self, _checker):
                    return None

                def process_image(self, image, blocks):
                    requests.append(
                        {
                            "mode": self.settings_page.get_tool_selection("ocr"),
                            "max_new_tokens": self.settings_page.get_paddleocr_vl_settings()[
                                "max_new_tokens"
                            ],
                            "source_code": blocks[0].source_lang,
                            "shape": image.shape,
                        }
                    )
                    blocks[0].text = "neutral recognized text"
                    blocks[0].texts = [blocks[0].text]
                    blocks[0].ocr_status = "ok"
                    self.last_page_profile = {"neutral_request_count": 1}
                    return blocks

            def run_in_worker(
                process,
                _progress,
                _error_handler,
                _finished,
                _discarded_callback=None,
            ):
                settings.tools["ocr"] = "PaddleOCR VL Spotting"
                settings.tools["translator"] = "Gemini-2.5-Pro"
                settings.project_tool_selections = None
                settings.tools["detector"] = "late-detector"
                settings.workflow_mode = "legacy_pipeline"
                settings.use_gpu = True
                settings.paddle["max_new_tokens"] = 777
                settings.llm["extra_context"] = "late context"
                settings.translation_rules[0]["sub"] = "late translation rule"
                controller.project_glossary[0]["translation"] = "late glossary"
                state["source_lang"] = "French"
                state["target_lang"] = "English"
                result = process()
                _finished()
                return result

            controller.run_threaded = run_in_worker
            with (
                mock.patch(
                    "controller.prepare_debug_artifact_run",
                    return_value=None,
                ),
                mock.patch(
                    "pipeline.stage_batched_processor.TextBlockDetector",
                    FakeDetector,
                ),
                mock.patch(
                    "pipeline.stage_batched_processor.OCRFactory.create_engine",
                    side_effect=lambda settings_page, *_args, **_kwargs: FakeOCREngine(
                        settings_page
                    ),
                ),
                mock.patch(
                    "pipeline.stage_batched_processor.assert_selected_windows_models_installed",
                    side_effect=lambda settings_page, source: installed.append(
                        (settings_page.get_tool_selection("ocr"), source)
                    ),
                ),
                mock.patch(
                    "pipeline.stage_batched_processor.open_stage_checkpoint_store",
                    return_value=None,
                ) as open_checkpoint_store,
                mock.patch(
                    "pipeline.stage_batched_processor.inspect_image_dimensions",
                    return_value=(16, 16),
                ),
                mock.patch.object(processor, "_shutdown_managed_runtimes"),
                mock.patch.object(processor, "_sample_performance_resources"),
                mock.patch.object(processor, "_record_stage_memory_telemetry"),
            ):
                self.assertTrue(
                    controller._start_batch_process_for_paths(
                        [image_path],
                        run_type="batch",
                    )
                )

            self.assertEqual(len(captured), 1)
            self.assertEqual(captured[0].page_languages[image_path], ("Japanese", "Korean"))
            open_checkpoint_store.assert_called_once()
            self.assertEqual(
                open_checkpoint_store.call_args.kwargs["image_paths"],
                [image_path],
            )
            self.assertEqual(
                open_checkpoint_store.call_args.kwargs[
                    "settings_identity_sha256"
                ],
                captured[0].identity_sha256,
            )
            self.assertEqual(installed, [("paddleocr_vl", "Japanese")])
            self.assertEqual(detected_with, [("paddleocr_vl", "RT-DETR-v2", (16, 16, 3))])
            self.assertEqual(
                captured[0].settings_page.get_tool_selection("translator"),
                "Custom Local Server(Gemma)",
            )
            self.assertEqual(
                requests,
                [
                    {
                        "mode": "paddleocr_vl",
                        "max_new_tokens": 128,
                        "source_code": "ja",
                        "shape": (16, 16, 3),
                    }
                ],
            )
            self.assertEqual(state["source_lang"], "Japanese")
            self.assertEqual(state["target_lang"], "Korean")
            self.assertEqual(state["processing_summary"]["device"], "cpu")
            self.assertEqual(state["processing_summary"]["ocr_key"], "paddleocr_vl")
            self.assertEqual(settings.tools["ocr"], "PaddleOCR VL Spotting")
            self.assertIsNone(settings.project_tool_selections)
            self.assertEqual(len(reports), 1)
            report_identity = reports[0]["execution_settings_identity"]
            self.assertEqual(report_identity["identity_sha256"], captured[0].identity_sha256)
            self.assertEqual(
                report_identity["stage_configuration_sha256"],
                captured[0].report_identity["stage_configuration_sha256"],
            )
            self.assertNotIn("ocr", report_identity["runtime_identity_sha256"])
            report_text = json.dumps(reports[0], ensure_ascii=False)
            for private_value in (
                "private-key",
                "ocr-secret",
                "translator-secret",
                "opening context",
                "term-a",
                "term-b",
                "late context",
                "late glossary",
            ):
                self.assertNotIn(private_value, report_text)
            self.assertEqual(
                {call.kwargs["workflow_mode"] for call in controller.emit_memlog.call_args_list},
                {"stage_batched_pipeline"},
            )
            self.assertFalse(processor._stage_run_lock.locked())
            controller._finish_batch_process_ui.assert_called_once()
            self.assertFalse(controller._batch_active)

    def test_credential_identity_uses_non_secret_allowlist(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        before = processor.capture_execution_settings(["synthetic-page-a"])

        settings.credentials.update(
            api_key="rotated-key",
            api_key_ocr="rotated-ocr-key",
            api_key_translator="rotated-translator-key",
            api_url="https://different-user:different-password@example.invalid/v1?api_key=rotated-url-key&deployment=stable",
        )
        after = processor.capture_execution_settings(["synthetic-page-a"])

        self.assertEqual(
            before.report_identity["stage_configuration_sha256"],
            after.report_identity["stage_configuration_sha256"],
        )
        rendered = json.dumps(after.to_report_dict(), ensure_ascii=False)
        for private_value in (
            "rotated-key", "rotated-ocr-key", "rotated-translator-key",
            "rotated-url-key", "different-user", "different-password",
        ):
            self.assertNotIn(private_value, rendered)
        signed_before = _safe_runtime_identity(
            {
                "endpoint": "https://user:pass@example.invalid/v1?X-Amz-Credential=first&api_key=first&deployment=stable",
            }
        )
        signed_after = _safe_runtime_identity(
            {
                "endpoint": "https://other:secret@example.invalid/v1?X-Amz-Credential=second&api_key=second&deployment=stable",
            }
        )
        self.assertIsNone(signed_before)
        self.assertIsNone(signed_after)
        self.assertEqual(signed_before, signed_after)
        self.assertIsNone(
            _safe_runtime_identity(
                {"endpoint": "https://example.invalid/tenant/secret/v1"}
            )
        )
        self.assertIsNone(
            _safe_runtime_identity(
                {"endpoint": "https://example.invalid/v1?code=private"}
            )
        )
        self.assertEqual(
            _safe_runtime_identity(
                {"endpoint": "http://[2001:db8::1]:18080/v1"}
            ),
            {
                "endpoint": {
                    "origin": "http://[2001:db8::1]:18080",
                    "path": "/v1",
                    "query": [],
                }
            },
        )
        query_order_a = _safe_runtime_identity(
            {
                "endpoint": "https://example.invalid/v1?api-version=2024-01-01&deployment=blue"
            }
        )
        query_order_b = _safe_runtime_identity(
            {
                "endpoint": "https://example.invalid/v1?deployment=blue&api-version=2024-01-01"
            }
        )
        self.assertNotEqual(query_order_a, query_order_b)
        self.assertNotEqual(
            _safe_runtime_identity(
                {"endpoint": "https://example.invalid/v1?api-version=2024-01-01"}
            ),
            _safe_runtime_identity(
                {"endpoint": "https://example.invalid/v1?api-version=2025-01-01"}
            ),
        )
        self.assertEqual(
            _safe_runtime_identity({"endpoint": "http://[invalid"}),
            None,
        )

        services = {
            "PaddleOCR VL": {
                "endpoint": "https://ocr.example.invalid/route",
                "model": "ocr-model-a",
                "api_key_ocr": "ocr-private",
            },
            "Custom Local Server(Gemma)": {
                "api_url": "https://translate.example.invalid/v1",
                "model": "gemma-model-a",
                "api_key": "translation-private",
            },
        }
        settings.get_credentials = lambda service="": dict(services.get(service, {}))
        scoped_before = processor.capture_execution_settings(["synthetic-page-a"])
        services["Custom Local Server(Gemma)"]["model"] = "gemma-model-b"
        translator_changed = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertEqual(
            scoped_before.report_identity["stage_configuration_sha256"]["ocr"],
            translator_changed.report_identity["stage_configuration_sha256"]["ocr"],
        )
        self.assertNotEqual(
            scoped_before.report_identity["stage_configuration_sha256"]["translate"],
            translator_changed.report_identity["stage_configuration_sha256"]["translate"],
        )
        services["PaddleOCR VL"]["model"] = "ocr-model-b"
        ocr_changed = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertNotEqual(
            scoped_before.report_identity["stage_configuration_sha256"]["ocr"],
            ocr_changed.report_identity["stage_configuration_sha256"]["ocr"],
        )

    def test_ocr_url_identity_omits_unsafe_values_and_keeps_dispatch_url(self):
        settings = _Settings()
        settings.tools["ocr"] = "HunyuanOCR"
        settings.hunyuan["server_url"] = (
            "https://user-a:password-a@example.invalid/tenant/secret-a"
            "?code=token-a"
        )
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main

        first = processor.capture_execution_settings(["synthetic-page-a"])
        settings.hunyuan["server_url"] = (
            "https://user-b:password-b@example.invalid/tenant/secret-b"
            "?code=token-b"
        )
        second = processor.capture_execution_settings(["synthetic-page-a"])

        self.assertEqual(
            first.report_identity["stage_configuration_sha256"]["ocr"],
            second.report_identity["stage_configuration_sha256"]["ocr"],
        )
        self.assertFalse(first.cacheable_stages["ocr"])
        self.assertFalse(second.cacheable_stages["ocr"])
        self.assertEqual(
            first.settings_page.get_hunyuan_ocr_settings()["server_url"],
            "https://user-a:password-a@example.invalid/tenant/secret-a?code=token-a",
        )

        settings.hunyuan["server_url"] = "http://127.0.0.1:28080/v1"
        default_route = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertTrue(default_route.cacheable_stages["ocr"])
        settings.hunyuan["server_url"] = (
            "http://127.0.0.1:28080/v1?api-version=2025-01-01"
        )
        versioned_route = processor.capture_execution_settings(["synthetic-page-a"])
        self.assertTrue(versioned_route.cacheable_stages["ocr"])
        self.assertNotEqual(
            default_route.report_identity["stage_configuration_sha256"]["ocr"],
            versioned_route.report_identity["stage_configuration_sha256"]["ocr"],
        )

    def test_legacy_ocr_cache_key_is_unchanged_and_run_identity_partitions_results(self):
        cache = CacheManager()
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        block = TextBlock(
            text_bbox=np.asarray([2, 3, 10, 11], dtype=np.int32),
            text="cached text",
            block_id="synthetic-block",
        )

        legacy_key = cache._get_ocr_cache_key(image, "Japanese", "HunyuanOCR", "cpu")
        self.assertEqual(
            legacy_key,
            cache._get_ocr_cache_key(image, "Japanese", "HunyuanOCR", "cpu"),
        )
        first = cache._get_ocr_cache_key(
            image, "Japanese", "HunyuanOCR", "cpu", cache_identity="config-a"
        )
        same = cache._get_ocr_cache_key(
            image, "Japanese", "HunyuanOCR", "cpu", cache_identity="config-a"
        )
        changed = cache._get_ocr_cache_key(
            image, "Japanese", "HunyuanOCR", "cpu", cache_identity="config-b"
        )
        cache._cache_ocr_results(first, [block])

        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)
        self.assertTrue(cache._can_serve_all_blocks_from_ocr_cache(same, [block]))
        self.assertFalse(cache._can_serve_all_blocks_from_ocr_cache(changed, [block]))
        self.assertEqual(len(legacy_key), 5)

    def test_non_paddle_cache_identity_uses_settings_and_observed_runtime(self):
        settings = _Settings()
        settings.tools["ocr"] = "HunyuanOCR"
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main

        class FakeRuntimeManager(LocalOCRRuntimeManager):
            def __init__(self):
                self._active_engine = "HunyuanOCR"
                self._hunyuan_ocr_runtime_contract_cache = SimpleNamespace(
                    llama_image_id="neutral-image-id",
                    volume_name="neutral-volume",
                    ready_manifest_sha256="neutral-ready-sha",
                    llama_image_ref="neutral-image-ref",
                    compose_file_sha256="neutral-compose-sha",
                    command_sha256="neutral-command-sha",
                    fingerprint="neutral-runtime-fingerprint-a",
                )

            def router_pair_for_engine(self, _engine, _settings):
                return None

            def should_manage_engine(self, _engine, _settings):
                return True

        manager = FakeRuntimeManager()
        main.local_ocr_runtime_manager = manager
        first = processor.capture_execution_settings(["synthetic-page-a"])
        processor._run_settings_snapshot = first
        first_key = processor._ocr_result_cache_identity(
            "HunyuanOCR", first.settings_page
        )
        same_key = processor._ocr_result_cache_identity(
            "HunyuanOCR", first.settings_page
        )

        settings.hunyuan["server_url"] = (
            "http://127.0.0.1:1/v1?api-version=2025-01-01"
        )
        second = processor.capture_execution_settings(["synthetic-page-a"])
        processor._run_settings_snapshot = second
        second_key = processor._ocr_result_cache_identity(
            "HunyuanOCR", second.settings_page
        )
        manager._hunyuan_ocr_runtime_contract_cache.fingerprint = "neutral-runtime-fingerprint-b"
        third_key = processor._ocr_result_cache_identity(
            "HunyuanOCR", second.settings_page
        )
        manager._hunyuan_ocr_runtime_contract_cache = None
        unavailable_key = processor._ocr_result_cache_identity(
            "HunyuanOCR", second.settings_page
        )

        self.assertIsNotNone(first_key)
        self.assertEqual(first_key, same_key)
        self.assertNotEqual(first_key, second_key)
        self.assertNotEqual(second_key, third_key)
        self.assertIsNone(unavailable_key)

    def test_non_router_ocr_missing_dispatch_identity_does_not_publish_cache(self):
        settings = _Settings()
        settings.tools["ocr"] = "HunyuanOCR"
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        processor._run_settings_snapshot = processor.capture_execution_settings(
            ["synthetic-page-a"]
        )
        processor._ocr_dispatch_identity = None
        processor.cache_manager = CacheManager()
        processor._source_lang_english = lambda source: source
        processor._ensure_source_image = mock.Mock()
        processor._record_source_unit_roster = mock.Mock()
        processor._record_source_output_relations = mock.Mock()
        processor._set_source_unit_status = mock.Mock()
        processor._ocr_quality_metrics = lambda _quality: {}

        runtime_identity = {
            "managed": True,
            "engine": "HunyuanOCR",
            "endpoint": "http://127.0.0.1:28080/v1",
            "runtime_fingerprint": "synthetic-runtime-a",
        }

        class FakeRuntimeManager(LocalOCRRuntimeManager):
            def __init__(self):
                self.require_loaded_calls = 0

            def router_pair_for_engine(self, _engine, _settings):
                return None

            def get_ocr_cache_identity(
                self, _engine, _settings, *, require_loaded=False
            ):
                if require_loaded:
                    self.require_loaded_calls += 1
                    if self.require_loaded_calls == 2:
                        return None
                return dict(runtime_identity)

        main.local_ocr_runtime_manager = FakeRuntimeManager()
        block = TextBlock(
            text_bbox=np.asarray([1, 1, 7, 7], dtype=np.int32),
            text_class="text_bubble",
            block_id="synthetic-block",
            source_lang="ja",
        )
        page = StagePageContext(
            image_path="synthetic-page-a",
            image_name="synthetic-page-a",
            source_lang="Japanese",
            target_lang="Korean",
            image=np.zeros((8, 8, 3), dtype=np.uint8),
            blk_list=[block],
        )

        class FakeEngine:
            last_page_profile = {}

            def process_image(self, _image, blocks):
                blocks[0].text = "recognized text"
                blocks[0].texts = ["recognized text"]
                blocks[0].ocr_status = "ok"

        engine = FakeEngine()
        with (
            mock.patch(
                "pipeline.stage_batched_processor.OCRFactory.create_engine",
                return_value=engine,
            ),
            mock.patch.object(
                processor.cache_manager,
                "_cache_ocr_results",
            ) as cache_write,
        ):
            result = processor._run_primary_ocr(
                page,
                {"primary_ocr_engine": "HunyuanOCR", "normalized_ocr_mode": "HunyuanOCR"},
            )

        self.assertEqual(block.text, "recognized text")
        self.assertEqual(result["cache_status"], "disabled")
        cache_write.assert_not_called()
        self.assertNotIn("ocr", processor._run_settings_snapshot.runtime_identity_sha256)

    def test_translation_factory_binds_ocr_and_scopes_snapshot_engines(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        first_snapshot = processor.capture_execution_settings(["synthetic-page-a"])

        class Engine:
            def initialize(self, settings_page, source, target, translator):
                self.settings_page = settings_page
                self.source = source
                self.target = target
                self.translator = translator

        with mock.patch.dict(TranslationFactory._engines, {}, clear=True):
            with mock.patch.object(
                TranslationFactory,
                "_get_engine_class",
                return_value=Engine,
            ):
                first = TranslationFactory.create_engine(
                    first_snapshot.settings_page,
                    "Japanese",
                    "Korean",
                    "Custom Local Server(Gemma)",
                    cache_scope="run-a",
                )
                reused = TranslationFactory.create_engine(
                    first_snapshot.settings_page,
                    "Japanese",
                    "Korean",
                    "Custom Local Server(Gemma)",
                    cache_scope="run-a",
                )
                other_scope = TranslationFactory.create_engine(
                    first_snapshot.settings_page,
                    "Japanese",
                    "Korean",
                    "Custom Local Server(Gemma)",
                    cache_scope="run-b",
                )
                settings.tools["ocr"] = "HunyuanOCR"
                second_snapshot = processor.capture_execution_settings(
                    ["synthetic-page-a"]
                )
                changed = TranslationFactory.create_engine(
                    second_snapshot.settings_page,
                    "Japanese",
                    "Korean",
                    "Custom Local Server(Gemma)",
                    cache_scope="run-a",
                )

                class TestLLM(BaseLLMTranslation):
                    def _perform_translation(self, _user, _system, _image):
                        return ""

                first_llm = object.__new__(TestLLM)
                first_llm.settings = first_snapshot.settings_page
                first_llm.source_lang = "Japanese"
                first_llm.translation_mode_label = "neutral"
                changed_llm = object.__new__(TestLLM)
                changed_llm.settings = second_snapshot.settings_page
                changed_llm.source_lang = "Japanese"
                changed_llm.translation_mode_label = "neutral"

                self.assertIs(first, reused)
                self.assertIsNot(first, other_scope)
                self.assertEqual(first._factory_cache_key, other_scope._factory_cache_key)
                self.assertIsNot(first, changed)
                self.assertNotEqual(first._factory_cache_key, changed._factory_cache_key)
                self.assertEqual(first_llm._resolved_ocr_engine(), "PaddleOCR VL")
                self.assertEqual(changed_llm._resolved_ocr_engine(), "HunyuanOCR")
                TranslationFactory.release_cache_scope("run-a")
                TranslationFactory.release_cache_scope("run-b")
                self.assertFalse(
                    any(key.startswith("stage-batch:run-") for key in TranslationFactory._engines)
                )

    def test_ocr_factory_reuses_within_run_and_releases_snapshot_engine(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        snapshot = processor.capture_execution_settings(["synthetic-page-a"])
        processor._run_settings_snapshot = snapshot

        with mock.patch.dict(OCRFactory._engines, {}, clear=True):
            with mock.patch.object(OCRFactory, "_create_new_engine", return_value=object()):
                first = OCRFactory.create_engine(
                    snapshot.settings_page,
                    "Japanese",
                    "PaddleOCR VL",
                    cache_scope="neutral-ocr-scope",
                )
                reused = OCRFactory.create_engine(
                    snapshot.settings_page,
                    "Japanese",
                    "PaddleOCR VL",
                    cache_scope="neutral-ocr-scope",
                )
                self.assertIs(first, reused)
                self.assertEqual(len(OCRFactory._engines), 1)
                OCRFactory.release_cache_scope("neutral-ocr-scope")
                self.assertFalse(
                    any(
                        key.startswith("stage-batch:neutral-ocr-scope:")
                        for key in OCRFactory._engines
                    )
                )

    def test_translate_all_uses_captured_context_glossary_and_corrections(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        snapshot = processor.capture_execution_settings(["synthetic-page-a"])
        processor._run_settings_snapshot = snapshot
        processor._stage_factory_cache_scope = "neutral-translation-trace"
        processor.cache_manager = CacheManager()
        processor._project_checkpoint_store = None
        processor._released_page_buffer_bytes = 0
        main.image_ctrl.update_processing_summary = mock.Mock()
        main.image_ctrl.mark_processing_stage = mock.Mock()
        main.image_skipped = SimpleNamespace(emit=mock.Mock())
        for method in (
            "_record_source_unit_roster",
            "_record_source_output_relations",
            "_record_performance_detail",
            "_record_performance_workload",
            "_record_stage_memory_telemetry",
            "_sample_performance_resources",
            "_set_current_image",
            "_report_runtime_progress",
            "emit_progress",
            "_emit_benchmark_event",
            "_persist_translation_state",
            "_record_source_unit_translation_results",
            "_raise_if_cancelled",
        ):
            setattr(processor, method, mock.Mock())

        settings.tools["ocr"] = "HunyuanOCR"
        settings.llm["extra_context"] = "late context"
        settings.translation_rules[0]["sub"] = "late correction"
        main.project_glossary[0]["translation"] = "late glossary"
        requests = []

        class FakeLLM(BaseLLMTranslation):
            def initialize(self, settings_page, source, target, translator):
                super().initialize(settings_page, source, target)
                self.translation_mode_label = translator

            def translate(
                self,
                blocks,
                image,
                extra_context,
                *,
                requested_indices=None,
                project_glossary=None,
            ):
                return super().translate(
                    blocks,
                    image,
                    extra_context,
                    project_glossary=project_glossary,
                )

            def _perform_translation(self, user_prompt, _system_prompt, _image):
                requests.append(
                    {
                        "ocr_engine": self._resolved_ocr_engine(),
                        "context": self.settings.get_llm_settings()["extra_context"],
                        "gemma": self.settings.get_gemma_local_server_settings(),
                        "rules": self.settings.get_translation_result_dictionary_rules(),
                        "normalized_input": self.last_translation_input_normalized_json,
                        "user_prompt": user_prompt,
                    }
                )
                return json.dumps({"block_0": "alpha"})

        block = TextBlock(
            text_bbox=np.asarray([2, 2, 12, 12], dtype=np.int32),
            text="alpha",
            text_class="text_bubble",
            source_lang="ja",
            direction="horizontal",
            processing_action="translate_inpaint",
        )
        page = StagePageContext(
            image_path="synthetic-page-a",
            image_name="synthetic-page-a",
            source_lang="Japanese",
            target_lang="Korean",
            image=np.zeros((16, 16, 3), dtype=np.uint8),
            blk_list=[block],
        )
        with (
            mock.patch.object(TranslationFactory, "_get_engine_class", return_value=FakeLLM),
            mock.patch(
                "pipeline.stage_batched_processor.Translator",
                wraps=Translator,
            ) as translator_factory,
        ):
            processor._translate_all([page])

        actual_identity = {"router": True, "route": "synthetic-gemma-route"}
        translator_factory.call_args.kwargs["runtime_identity_observer"](
            actual_identity
        )
        self.assertEqual(
            snapshot.runtime_identity_sha256["translate"],
            _settings_sha256(_safe_runtime_identity(actual_identity)),
        )

        self.assertFalse(page.failed_stage, page.failed_reason)
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["ocr_engine"], "PaddleOCR VL")
        self.assertEqual(requests[0]["context"], "opening context")
        self.assertEqual(requests[0]["gemma"]["chunk_size"], 32)
        self.assertEqual(requests[0]["rules"][0]["sub"], "beta")
        self.assertTrue("term-a" in requests[0]["user_prompt"])
        self.assertTrue("term-b" in requests[0]["user_prompt"])
        self.assertFalse("late context" in requests[0]["user_prompt"])
        self.assertFalse("late glossary" in requests[0]["user_prompt"])
        self.assertEqual(block.translation, "beta")
        TranslationFactory.release_cache_scope("neutral-translation-trace")

    def test_deferred_router_cold_miss_records_only_loaded_dispatch_identity(self):
        settings = _Settings()
        settings.paddle.update(persistent_cache_enabled=True)
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        snapshot = processor.capture_execution_settings(["synthetic-page-a"])
        processor._run_settings_snapshot = snapshot
        processor._stage_factory_cache_scope = "neutral-ocr-run"
        processor._ocr_dispatch_identity = None
        processor.cache_manager = CacheManager()
        processor._project_checkpoint_store = None
        processor._paddleocr_cache_store = None
        processor._render_context_cache = None
        processor._runtime_resource_arbiter = lambda: None
        processor._measure_performance = lambda **_kwargs: nullcontext()
        processor._get_paddleocr_cache_store = lambda: SimpleNamespace()
        for method in (
            "_canonicalize_ocr_inputs", "_emit_benchmark_event", "emit_progress",
            "_set_current_image", "_start_page_summary", "_log_page_start",
            "_record_source_unit_roster", "_record_source_output_relations",
            "_record_performance_workload", "_sample_performance_resources",
            "_record_performance_detail",
            "_record_stage_memory_telemetry", "_release_source_image",
            "_persist_ocr_state", "_log_ocr_quality", "_shutdown_runtime_with_retry",
        ):
            setattr(processor, method, mock.Mock())
        processor._await_ocr_runtime = lambda _policy: manager.load_ocr()
        processor._prepare_project_ocr_hits = mock.Mock()
        processor._ocr_quality_metrics = lambda _quality: {}
        main.image_ctrl.mark_processing_stage = mock.Mock()
        main.image_ctrl.update_processing_summary = mock.Mock()

        class FakeRouterManager(LocalOCRRuntimeManager):
            def __init__(self):
                self.generation = 0
                self.loaded_model = None
                self.fingerprint = "neutral-router-contract"
                self.lease_count = 0
                self.identity_observations = []

            def router_pair_for_engine(self, _engine, _settings_page):
                return SimpleNamespace(
                    kind=SimpleNamespace(value="crop"),
                    ocr_alias="paddle-ocr-alias",
                )

            def get_ocr_cache_identity(
                self, engine, _settings_page, *, require_loaded=False
            ):
                if require_loaded and self.loaded_model != "paddle-ocr-alias":
                    return None
                identity = {
                    "identity_schema_version": 4,
                    "managed": True,
                    "router": True,
                    "router_pair": "crop",
                    "router_fingerprint": self.fingerprint,
                    "router_model_generation": self.generation,
                    "router_loaded_model": self.loaded_model,
                    "engine": engine,
                    "endpoint": "http://127.0.0.1:18000/v1",
                    "model_name": "paddle-ocr-alias",
                }
                self.identity_observations.append(dict(identity))
                return identity

            def router_inference_lease(self, _engine, _settings_page, **_kwargs):
                @contextmanager
                def lease():
                    if self.loaded_model != "paddle-ocr-alias":
                        raise RuntimeError("neutral Router model was not loaded")
                    self.lease_count += 1
                    yield

                return lease()

            def load_ocr(self):
                self.generation += 1
                self.loaded_model = "paddle-ocr-alias"

        manager = FakeRouterManager()
        main.local_ocr_runtime_manager = manager
        processor._paddleocr_cache_identity = processor._stable_ocr_cache_identity(
            manager.get_ocr_cache_identity("PaddleOCR VL", snapshot.settings_page)
        )
        block = TextBlock(
            text_bbox=np.asarray([2, 2, 20, 14], dtype=np.int32),
            text_class="text_bubble",
            source_lang="ja",
            direction="horizontal",
        )
        page = StagePageContext(
            image_path="synthetic-page-a",
            image_name="synthetic-page-a",
            source_lang="Japanese",
            target_lang="Korean",
            directory="synthetic-output",
            image=np.zeros((32, 32, 3), dtype=np.uint8),
            source_pixel_count=32 * 32,
            source_decoded_sha256="synthetic-source-sha",
            project_checkpoint_page_key="synthetic-page-key",
            detection_fingerprint="synthetic-detection-fingerprint",
            blk_list=[block],
        )

        class FakePaddleEngine(PaddleOCRVLEngine):
            def __init__(self):
                super().__init__()
                self.plan_identity = None
                self.request_count = 0
                self.blocks = []

            def prepare_persistent_cache(self, _image, blocks, _store, runtime_identity):
                self.blocks = blocks
                self.plan_identity = dict(runtime_identity)
                return SimpleNamespace(
                    requires_runtime=True,
                    lookup_disabled=False,
                    all_hit=False,
                    hit_count=0,
                )

            def process_persistent_cache_plan(self, _plan):
                with self._inference_lease():
                    self.request_count += 1
                    for block in self.blocks:
                        block.text = "recognized text"
                        block.texts = ["recognized text"]
                    self.last_page_profile = {"request_count": 1}

            def build_persistent_cache_records(self, _plan):
                return []

        engine = FakePaddleEngine()
        with (
            mock.patch.dict(OCRFactory._engines, {}, clear=True),
            mock.patch.object(OCRFactory, "_create_new_engine", return_value=engine),
            mock.patch(
                "pipeline.stage_batched_processor.summarize_ocr_quality",
                return_value={"low_quality": False, "non_empty": 1, "total": 1},
            ),
        ):
            processor._ocr_all(
                [page],
                {
                    "primary_ocr_engine": "PaddleOCR VL",
                    "normalized_ocr_mode": "paddleocr_vl",
                },
            )

        self.assertEqual(manager.generation, 1)
        self.assertEqual(manager.lease_count, 1)
        self.assertEqual(engine.request_count, 1)
        self.assertEqual(page.failed_stage, "")
        self.assertNotIn("router_model_generation", engine.plan_identity)
        actual_identity = manager.get_ocr_cache_identity(
            "PaddleOCR VL", snapshot.settings_page, require_loaded=True
        )
        self.assertEqual(
            snapshot.runtime_identity_sha256["ocr"],
            _settings_sha256(_safe_runtime_identity(actual_identity)),
        )

        reports = []
        main.batch_report_ctrl = SimpleNamespace(
            register_pipeline_run_report=lambda report: reports.append(report) or True
        )
        processor._performance_telemetry = lambda: SimpleNamespace(
            snapshot=lambda: {}
        )
        processor._click_to_now_seconds = lambda: 1.0
        processor._run_started_wall_text = lambda: "synthetic-time"
        processor._page_outcomes = lambda _pages, **_kwargs: []
        self.assertEqual(
            processor._write_run_report(
                [page],
                output_summary={"input_count": 1, "output_count": 1},
                processing_status="completed",
                cleanup_status="completed",
            ),
            "",
        )
        self.assertEqual(
            reports[0]["execution_settings_identity"]["runtime_identity_sha256"]["ocr"],
            _settings_sha256(_safe_runtime_identity(actual_identity)),
        )
        expected_runtime_identity = processor._stable_ocr_cache_identity(
            actual_identity
        )
        manager.fingerprint = "neutral-router-contract-changed"
        with self.assertRaisesRegex(RuntimeError, "changed_before_dispatch"):
            with processor._ocr_router_inference_lease(
                manager,
                "PaddleOCR VL",
                snapshot.settings_page,
                device="cpu",
                expected_runtime_identity=expected_runtime_identity,
            ):
                pass

    def test_translation_lease_reports_actual_router_identity_only(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        snapshot = processor.capture_execution_settings(["synthetic-page-a"])
        processor._run_settings_snapshot = snapshot
        identity = {
            "managed": True,
            "router": True,
            "router_fingerprint": "neutral-gemma-router",
            "router_pair": "crop",
            "router_model_generation": 1,
            "api_base_url": "http://127.0.0.1:18080/v1",
            "model_name": "neutral-gemma-model",
        }

        class FakeGemmaManager(LocalGemmaRuntimeManager):
            def __init__(self):
                self.lease_count = 0

            @contextmanager
            def router_inference_lease(self, _settings):
                self.lease_count += 1
                yield

            def get_translation_cache_identity(self, _settings):
                return dict(identity)

        class FakeEngine:
            def configure_translation_memory(self, _store, _settings):
                return None

            def configure_runtime_hooks(self, **hooks):
                self.hooks = hooks

        manager = FakeGemmaManager()
        engine = FakeEngine()
        main.local_translation_runtime_manager = manager
        with tempfile.TemporaryDirectory() as temp_dir:
            main.translation_memory_store = TranslationMemoryStore(
                Path(temp_dir) / "neutral-tm.sqlite3"
            )
            with mock.patch(
                "modules.translation.processor.TranslationFactory.create_engine",
                return_value=engine,
            ):
                from modules.translation.processor import Translator

                Translator(
                    main,
                    "Japanese",
                    "Korean",
                    project_glossary=snapshot.project_glossary,
                    settings_page=snapshot.settings_page,
                    language_mapping=snapshot.language_mapping,
                    runtime_identity_observer=lambda value: snapshot.record_runtime_identity(
                        "translate", value
                    ),
                )
            self.assertNotIn("translate", snapshot.runtime_identity_sha256)
            self.assertIsNone(engine.hooks["runtime_identity_provider"]())
            with engine.hooks["inference_lease_factory"]():
                pass
            self.assertEqual(manager.lease_count, 1)
            self.assertEqual(
                snapshot.runtime_identity_sha256["translate"],
                _settings_sha256(_safe_runtime_identity(identity)),
            )
            reports = []
            main.batch_report_ctrl = SimpleNamespace(
                register_pipeline_run_report=lambda report: reports.append(report)
                or True
            )
            processor._performance_telemetry = lambda: SimpleNamespace(
                snapshot=lambda: {}
            )
            processor._click_to_now_seconds = lambda: 1.0
            processor._run_started_wall_text = lambda: "synthetic-time"
            processor._page_outcomes = lambda _pages, **_kwargs: []
            self.assertEqual(
                processor._write_run_report(
                    [],
                    output_summary={"input_count": 0, "output_count": 0},
                    processing_status="completed",
                    cleanup_status="completed",
                ),
                "",
            )
            report_identity = reports[0]["execution_settings_identity"]
            self.assertEqual(
                report_identity["runtime_identity_sha256"]["translate"],
                snapshot.runtime_identity_sha256["translate"],
            )
            self.assertNotIn(
                identity["api_base_url"],
                json.dumps(report_identity, ensure_ascii=False),
            )
            identity["router_model_generation"] = 2
            with self.assertRaisesRegex(RuntimeError, "runtime identity changed"):
                with engine.hooks["inference_lease_factory"]():
                    pass
            main.translation_memory_store.close()

    def test_direct_pipeline_gate_uses_captured_settings_view(self):
        settings = _Settings()
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        processor._recent_page_durations = []
        processor._benchmark_stage_ceiling = lambda: None
        processor._measure_performance = lambda **_kwargs: nullcontext()
        processor._emit_benchmark_event = mock.Mock()
        processor._record_performance_workload = mock.Mock()
        processor._reset_prewarm_lifecycle = mock.Mock()
        processor._finalize_batch_run = mock.Mock()

        preflight_calls = 0

        def preflight_stop(_paths, **_kwargs):
            nonlocal preflight_calls
            preflight_calls += 1
            self.assertEqual(processor._settings_page().get_tool_selection("ocr"), "PaddleOCR VL")
            if preflight_calls == 2:
                borrowed_snapshot.settings_page._values["tools"]["ocr"] = "HunyuanOCR"
            raise RuntimeError("neutral preflight stop")

        main.file_handler.preflight_for_processing = preflight_stop
        original_capture = processor.capture_execution_settings
        borrowed_snapshot = original_capture(["synthetic-page-a"])

        def capture_then_change_live(path_list):
            captured = original_capture(path_list)
            settings.tools["ocr"] = "HunyuanOCR"
            return captured

        processor.capture_execution_settings = capture_then_change_live
        pipeline = ComicTranslatePipeline.__new__(ComicTranslatePipeline)
        pipeline.main_page = main
        pipeline.stage_batched_processor = processor
        pipeline.batch_processor = mock.Mock()
        observed = []

        with mock.patch(
            "pipeline.stage_batched_processor.assert_selected_windows_models_installed",
            side_effect=lambda page, source: observed.append(
                (page.get_tool_selection("ocr"), source)
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "neutral preflight stop"):
                pipeline.batch_process(["synthetic-page-a"])
            with self.assertRaisesRegex(RuntimeError, "neutral preflight stop"):
                processor.batch_process(
                    ["synthetic-page-a"],
                    execution_settings=borrowed_snapshot,
                )

        self.assertEqual(
            observed,
            [("PaddleOCR VL", "Japanese"), ("PaddleOCR VL", "Japanese")],
        )
        self.assertEqual(borrowed_snapshot.runtime_identity_sha256, {})
        self.assertEqual(settings.get_tool_selection("ocr"), "HunyuanOCR")
        pipeline.batch_processor.batch_process.assert_not_called()

    def test_controller_archive_callback_uses_snapshot_export_settings(self):
        settings = _Settings()
        settings.export.update(
            {
                "resolved_automatic_output_target": "single_archive",
                "resolved_automatic_output_archive_format": "zip",
                "resolved_automatic_output_archive_image_format": "jpg",
                "resolved_automatic_output_archive_compression_level": 0,
            }
        )
        main, _states = self._main(settings)
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        processor._stage_run_lock = threading.Lock()
        processor._stage_run_lock_token = None
        processor._batch_process_owned = mock.Mock(return_value=None)
        page_path = "synthetic-page-a"
        snapshot, reservation_token = processor.reserve_execution_settings([page_path])
        processor.batch_process(
            [page_path],
            execution_settings=snapshot,
            run_lock_token=reservation_token,
        )
        self.assertTrue(processor._stage_run_lock.locked())

        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "source.png"
            Image.new("RGB", (8, 8), color=(25, 40, 60)).save(source_path)
            managed_output = os.environ.get("CT_VALIDATION_OUTPUT_DIR")
            output_root = (
                Path(managed_output) / ("archive-output-" + Path(sys.prefix).name.lstrip("."))
                if managed_output
                else Path(temp_dir) / "output"
            )
            output_root.mkdir(parents=True)
            controller = ComicTranslate.__new__(ComicTranslate)
            controller._memlogger = None
            controller._is_shutting_down = False
            controller._batch_pause_requested = False
            controller._batch_cancel_requested = False
            controller._batch_failed = False
            controller._batch_active = True
            controller._current_batch_run_type = "batch"
            controller.settings_page = settings
            controller.selected_batch = [page_path]
            controller._active_stage_export_settings = dict(snapshot.export_settings)
            controller._active_stage_run_processor = processor
            controller._active_stage_run_token = reservation_token
            callback_token = object()
            controller._active_batch_callback_token = callback_token
            controller.image_files = [page_path]
            controller.image_states = {
                page_path: {
                    "processing_summary": {
                        "translated_image_path": str(source_path),
                        "export_root": str(output_root),
                    }
                }
            }
            controller.export_source_by_path = {}
            controller.project_file = None
            controller.temp_dir = temp_dir
            controller.file_handler = SimpleNamespace(archive_info=None)
            controller.project_ctrl = SimpleNamespace(
                _get_export_bundle_name=lambda: "synthetic-bundle"
            )
            controller.image_ctrl = SimpleNamespace(
                update_processing_summary=mock.Mock()
            )
            controller.cancel_button = SimpleNamespace(setEnabled=mock.Mock())
            controller._last_runtime_preview_path = ""
            controller.tr = lambda text: text
            controller._emit_archive_finalization_progress = mock.Mock()
            controller.on_runtime_progress_update = mock.Mock()
            live_export = dict(settings.export)
            live_export.update(
                {
                    "resolved_automatic_output_target": "individual_images",
                    "resolved_automatic_output_archive_format": "cbz",
                    "resolved_automatic_output_archive_image_format": "png",
                    "resolved_automatic_output_archive_compression_level": 9,
                }
            )
            controller.get_resolved_export_settings = lambda: dict(live_export)
            completed = []
            controller._finish_batch_process_ui = lambda **kwargs: completed.append(kwargs)

            deferred_archives = []

            def defer_archive(worker, on_result, on_error, on_finished):
                deferred_archives.append(
                    {
                        "worker": worker,
                        "on_result": on_result,
                        "on_error": on_error,
                        "on_finished": on_finished,
                    }
                )

            controller.run_threaded_immediate = defer_archive
            compression_levels = []
            original_make_archive = controller_module.make_archive

            def record_compression(*args, **kwargs):
                compression_levels.append(kwargs.get("compresslevel"))
                return original_make_archive(*args, **kwargs)

            with mock.patch("controller.make_archive", side_effect=record_compression):
                pipeline = ComicTranslatePipeline.__new__(ComicTranslatePipeline)
                pipeline.main_page = controller
                pipeline.stage_batched_processor = processor
                pipeline.batch_processor = mock.Mock()
                controller.pipeline = pipeline
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    pipeline.batch_process([page_path])
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    processor.batch_process([page_path])
                settings.workflow_mode = "legacy_pipeline"
                with self.assertRaisesRegex(RuntimeError, "already active"):
                    pipeline.batch_process([page_path])
                pipeline.batch_processor.batch_process.assert_not_called()
                settings.workflow_mode = "stage_batched_pipeline"

                controller.on_batch_process_finished(callback_token)
                self.assertIsNone(controller._active_stage_export_settings)
                self.assertTrue(processor._stage_run_lock.locked())
                first_archive = deferred_archives[0]
                live_export["resolved_automatic_output_archive_format"] = "cbz"
                try:
                    first_archive["on_result"](first_archive["worker"]())
                except Exception as exc:
                    first_archive["on_error"](
                        (type(exc), exc, "neutral traceback")
                    )
                first_archive["on_finished"]()
                legacy_archive = ComicTranslate._build_single_archive_output(
                    controller,
                    [page_path],
                )

            self.assertEqual(len(completed), 1)
            self.assertEqual(completed[0]["archive_status"], "completed", completed[0])
            archive_path = Path(completed[0]["archive_path"])
            self.assertTrue(archive_path.name.endswith(".zip"))
            with ZipFile(archive_path) as archive:
                archive_members = archive.namelist()
                self.assertEqual(len(archive_members), 1)
                self.assertTrue(archive_members[0].endswith(".jpg"))
            controller.image_ctrl.update_processing_summary.assert_called_once()
            self.assertEqual(
                controller.image_ctrl.update_processing_summary.call_args.args[0],
                page_path,
            )
            applied_archive_path = (
                controller.image_ctrl.update_processing_summary.call_args.args[1][
                    "translated_image_path"
                ]
            )
            self.assertEqual(
                applied_archive_path,
                str(archive_path),
            )
            print(f"synthetic_archive_path={archive_path}")
            print(f"applied_archive_path={applied_archive_path}")
            if managed_output:
                evidence_name = "archive-apply-evidence-" + Path(sys.prefix).name.lstrip(".") + ".json"
                Path(managed_output, evidence_name).write_text(
                    json.dumps(
                        {
                            "archive_path": str(archive_path),
                            "applied_archive_path": applied_archive_path,
                            "paths_match": applied_archive_path == str(archive_path),
                            "archive_exists": archive_path.is_file(),
                            "archive_member_count": len(archive_members),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            self.assertEqual(
                snapshot.report_identity["stage_configuration_sha256"]["output"],
                _settings_sha256(snapshot.export_settings),
            )
            self.assertFalse(controller._batch_active)
            self.assertIsNone(controller._active_stage_export_settings)
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertIsNone(controller._active_stage_run_token)

            self.assertEqual(compression_levels, [0, 9])
            self.assertTrue(str(legacy_archive["archive_path"]).endswith(".cbz"))
            with ZipFile(legacy_archive["archive_path"]) as archive:
                self.assertTrue(archive.namelist()[0].endswith(".png"))

            pipeline.batch_process([page_path])
            self.assertEqual(processor._batch_process_owned.call_count, 2)

            failed_snapshot, failed_token = processor.reserve_execution_settings(
                [page_path]
            )
            processor.batch_process(
                [page_path],
                execution_settings=failed_snapshot,
                run_lock_token=failed_token,
            )
            failed_callback_token = object()
            controller._active_batch_callback_token = failed_callback_token
            controller._active_stage_run_processor = processor
            controller._active_stage_run_token = failed_token
            controller._active_stage_export_settings = dict(
                failed_snapshot.export_settings
            )
            controller._batch_active = True
            controller._batch_cancel_requested = False
            controller._batch_pause_requested = False
            controller._batch_failed = False
            controller.selected_batch = [page_path]
            controller._current_batch_run_type = "batch"
            controller.on_batch_process_finished(failed_callback_token)
            failed_archive = deferred_archives[1]
            first_archive["on_finished"]()
            self.assertIs(controller._active_batch_callback_token, failed_callback_token)
            self.assertTrue(processor._stage_run_lock.locked())
            failed_archive["on_error"](
                (RuntimeError, RuntimeError("synthetic archive failure"), "neutral traceback")
            )
            failed_archive["on_finished"]()
            self.assertEqual(completed[-1]["archive_status"], "failed")
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertFalse(controller._batch_active)

            cancelled_snapshot, cancelled_token = processor.reserve_execution_settings(
                [page_path]
            )
            processor.batch_process(
                [page_path],
                execution_settings=cancelled_snapshot,
                run_lock_token=cancelled_token,
            )
            cancelled_callback_token = object()
            controller._active_batch_callback_token = cancelled_callback_token
            controller._active_stage_run_processor = processor
            controller._active_stage_run_token = cancelled_token
            controller._active_stage_export_settings = dict(
                cancelled_snapshot.export_settings
            )
            controller._batch_active = True
            controller._batch_cancel_requested = True
            controller._batch_pause_requested = False
            controller._batch_failed = False
            controller.selected_batch = [page_path]
            controller._current_batch_run_type = "batch"
            scheduled_before_cancel = len(deferred_archives)
            controller.on_batch_process_finished(cancelled_callback_token)
            self.assertEqual(len(deferred_archives), scheduled_before_cancel)
            self.assertTrue(completed[-1]["was_cancelled"])
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertFalse(controller._batch_active)

            launch_snapshot, launch_token = processor.reserve_execution_settings(
                [page_path]
            )
            processor.batch_process(
                [page_path],
                execution_settings=launch_snapshot,
                run_lock_token=launch_token,
            )
            launch_callback_token = object()
            controller._active_batch_callback_token = launch_callback_token
            controller._active_stage_run_processor = processor
            controller._active_stage_run_token = launch_token
            controller._active_stage_export_settings = dict(
                launch_snapshot.export_settings
            )
            controller._batch_active = True
            controller._batch_cancel_requested = False
            controller._batch_pause_requested = False
            controller._batch_failed = False
            controller.selected_batch = [page_path]
            controller._current_batch_run_type = "batch"
            controller.run_threaded_immediate = mock.Mock(
                side_effect=RuntimeError("synthetic archive start failure")
            )
            controller.on_batch_process_finished(launch_callback_token)
            self.assertEqual(completed[-1]["archive_status"], "failed")
            self.assertFalse(processor._stage_run_lock.locked())
            self.assertFalse(controller._batch_active)


if __name__ == "__main__":
    unittest.main()
