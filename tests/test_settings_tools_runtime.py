from __future__ import annotations

import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtTest, QtWidgets

from app.ui.settings.settings_page import SettingsPage
from modules.ocr.selection import (
    LEGACY_PAGE_WORKFLOW_MODE,
    OCR_MODE_PADDLE_VL,
    OCR_MODE_PADDLE_VL_SPOTTING,
    STAGE_BATCHED_WORKFLOW_MODE,
)
from modules.translation.translation_memory import TranslationMemoryStore
from modules.utils import windows_installation
from modules.utils.download import application_model_profile
from scripts.windows_install_state import CORE_MANAGED_RUNTIMES, FULL_MANAGED_RUNTIMES


class _Signal:
    def connect(self, *_args, **_kwargs) -> None:
        return None


class _FakeUpdateChecker:
    def __init__(self, *_args, **_kwargs) -> None:
        self.update_available = _Signal()
        self.up_to_date = _Signal()
        self.error_occurred = _Signal()
        self.download_progress = _Signal()
        self.download_finished = _Signal()


class SettingsToolsRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        self._temp_dir = tempfile.TemporaryDirectory()
        self._translation_memory_stores: list[TranslationMemoryStore] = []
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.Format.IniFormat)
        QtCore.QSettings.setPath(
            QtCore.QSettings.Format.IniFormat,
            QtCore.QSettings.Scope.UserScope,
            self._temp_dir.name,
        )
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.clear()
        settings.sync()

    def tearDown(self) -> None:
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.clear()
        settings.sync()
        for store in self._translation_memory_stores:
            store.close()
        self._temp_dir.cleanup()

    def _make_translation_memory_store(self) -> TranslationMemoryStore:
        store = TranslationMemoryStore(
            Path(self._temp_dir.name) / "translation-memory.sqlite3"
        )
        self._translation_memory_stores.append(store)
        return store

    def _make_page(self, parent=None) -> SettingsPage:
        patchers = [
            mock.patch("app.ui.settings.settings_page.UpdateChecker", _FakeUpdateChecker),
            mock.patch("app.ui.settings.notifications_page.get_music_dir", return_value=Path(self._temp_dir.name)),
            mock.patch("app.ui.settings.notifications_page.list_music_wav_files", return_value=["notify.wav"]),
            mock.patch(
                "app.ui.settings.user_dictionaries_page.TranslationMemoryStore",
                side_effect=self._make_translation_memory_store,
            ),
        ]
        stack = ExitStack()
        for patcher in patchers:
            stack.enter_context(patcher)
        self.addCleanup(stack.close)
        page = SettingsPage(parent)
        self.addCleanup(page.deleteLater)
        return page

    def test_default_mode_uses_stage_batched_and_ctd_mask_refiner(self) -> None:
        page = self._make_page()
        page.load_settings()

        self.assertEqual(page.get_mask_inpaint_mode(), "rtdetr_legacy_bbox_source_lama")
        self.assertEqual(
            page.ui.tools_page.automatic_runtime_value_label.text(),
            "RT-DETR-v2 + CTD Line Protect + Source LaMa",
        )
        self.assertEqual(page.get_workflow_mode(), "stage_batched_pipeline")
        self.assertEqual(page.get_tool_selection("inpainter"), "lama_large_512px")
        self.assertFalse(page.ui.inpainter_combo.isEnabled())
        self.assertEqual(page.get_tool_selection("detector"), "RT-DETR-v2")
        self.assertFalse(page.ui.detector_combo.isEnabled())
        self.assertFalse(hasattr(page.ui, "mask_inpaint_mode_combo"))
        self.assertFalse(hasattr(page.ui, "mask_refiner_combo"))
        self.assertFalse(hasattr(page.ui, "ctd_settings_widget"))
        self.assertEqual(page.get_mask_refiner_settings()["mask_refiner"], "ctd")
        self.assertTrue(page.get_mask_refiner_settings()["keep_existing_lines"])
        self.assertTrue(
            page.ui.project_checkpoint_enabled_checkbox.isChecked()
        )
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        self.assertEqual(
            settings.value(
                "project_checkpoint/default_version",
                0,
                type=int,
            ),
            1,
        )

    def test_project_tool_selections_stay_local_and_reject_unknown_ids(self) -> None:
        main = QtWidgets.QWidget()
        self.addCleanup(main.deleteLater)
        main.project_file = "synthetic-project.ctpr"
        main.project_tool_selections = None
        main.image_files = ["synthetic-page.png"]
        main.webtoon_mode = False
        main.mark_project_dirty = mock.Mock()
        main.manual_radio = QtWidgets.QRadioButton(main)
        main.automatic_radio = QtWidgets.QRadioButton(main)
        main.automatic_radio.setChecked(True)
        main.webtoon_toggle = QtWidgets.QToolButton(main)
        main.webtoon_toggle.setCheckable(True)
        page = self._make_page(parent=main)
        main.webtoon_toggle.toggled.connect(
            lambda enabled: setattr(main, "webtoon_mode", enabled)
        )
        page.set_project_tool_selection_editor_enabled(True)
        page._set_workflow_mode(STAGE_BATCHED_WORKFLOW_MODE)
        project_page = page.ui.project_page
        translator_combo = project_page.project_tool_selection_combos["translator"]
        self.assertEqual(
            set(project_page.project_tool_selection_combos),
            {"ocr", "translator"},
        )
        self.assertEqual(
            project_page.project_tool_selection_status_label.text(),
            "Eligible for non-webtoon Stage-Batched batch runs.",
        )
        main.manual_radio.setChecked(True)
        self.assertEqual(
            project_page.project_tool_selection_status_label.text(),
            "Inactive: current mode uses global settings.",
        )
        main.automatic_radio.setChecked(True)
        self.assertEqual(
            project_page.project_tool_selection_status_label.text(),
            "Eligible for non-webtoon Stage-Batched batch runs.",
        )

        self.assertEqual(
            translator_combo.itemText(0),
            f"Use global setting: {page.get_tool_display_text('translator')}",
        )
        global_translator = page.get_tool_selection("translator")
        translator_combo.setCurrentIndex(translator_combo.findData("GPT-4.1"))

        self.assertEqual(
            page.get_project_tool_selections(),
            {"translator": "GPT-4.1"},
        )
        self.assertEqual(main.project_tool_selections, {"translator": "GPT-4.1"})
        self.assertEqual(page.get_tool_selection("translator"), global_translator)
        self.assertFalse(page.has_pending_save())
        main.mark_project_dirty.assert_called_once_with()

        page.set_project_tool_selections(
            {"ocr": "hunyuanocr", "translator": "GPT-4.1"}
        )
        self.assertEqual(
            page.get_project_tool_selections(),
            {"ocr": "hunyuanocr", "translator": "GPT-4.1"},
        )
        page._set_workflow_mode(LEGACY_PAGE_WORKFLOW_MODE)
        self.assertEqual(
            project_page.project_tool_selection_status_label.text(),
            "Inactive: current mode uses global settings.",
        )
        self.assertEqual(
            page.get_project_tool_selections(),
            {"ocr": "hunyuanocr", "translator": "GPT-4.1"},
        )
        page._set_workflow_mode(STAGE_BATCHED_WORKFLOW_MODE)
        main.webtoon_toggle.click()
        QtWidgets.QApplication.processEvents()
        self.assertTrue(main.webtoon_mode)
        self.assertEqual(
            project_page.project_tool_selection_status_label.text(),
            "Inactive: current mode uses global settings.",
        )
        self.assertEqual(
            page.get_project_tool_selections(),
            {"ocr": "hunyuanocr", "translator": "GPT-4.1"},
        )
        main.webtoon_toggle.click()
        QtWidgets.QApplication.processEvents()
        self.assertFalse(main.webtoon_mode)
        self.assertEqual(
            project_page.project_tool_selection_status_label.text(),
            "Eligible for non-webtoon Stage-Batched batch runs.",
        )
        with self.assertRaisesRegex(ValueError, "project tool selections"):
            page.normalize_project_tool_selections(
                {"translator": "unknown-provider"}
            )
        for fixed_selection in (
            {"detector": "RT-DETR-v2"},
            {"inpainter": "lama_large_512px"},
        ):
            with self.assertRaisesRegex(ValueError, "project tool selections"):
                page.normalize_project_tool_selections(fixed_selection)

        page.ui.translator_combo.setCurrentIndex(
            page.ui.translator_combo.findData("GPT-4.1")
        )
        self.assertEqual(
            translator_combo.itemText(0),
            "Use global setting: GPT-4.1",
        )

    def test_spotting_selection_requires_its_windows_install_seal(self) -> None:
        spotting = OCR_MODE_PADDLE_VL_SPOTTING
        crop = OCR_MODE_PADDLE_VL
        spotting_runtime = "PaddleOCR-VL-Spotting-llama.cpp"
        root = Path(self._temp_dir.name)
        state_dir = root / ".comic-bootstrap"
        state_dir.mkdir()
        settings = QtCore.QSettings(str(root / "spotting.ini"), QtCore.QSettings.Format.IniFormat)
        store = mock.Mock()
        store.list_tm_entries.return_value = []
        store.stats.return_value = {"disabled": True, "disabled_reason": "synthetic"}
        cases = (
            ("core", "cuda12", "core", "setup_full.bat"),
            ("missing_runtime", "cuda13", "full", "setup_full_cuda13.bat"),
            ("missing_core_model", "cuda13", "full", "setup_full_cuda13.bat"),
            ("ready", "cuda13", "full", None),
            ("unmanaged", "", "core", None),
        )
        for name, runtime, tier, setup_bat in cases:
            with self.subTest(state=name):
                models = sorted(model.value for model in application_model_profile(tier))
                if name == "missing_core_model":
                    models.remove(min(windows_installation.CORE_APPLICATION_MODEL_IDS))
                runtimes = set(FULL_MANAGED_RUNTIMES if tier == "full" else CORE_MANAGED_RUNTIMES)
                if name == "missing_runtime":
                    runtimes.remove(spotting_runtime)
                state = {
                    "provisioned_tier": tier,
                    "application_models": [
                        {"id": model, "files": [{"path": "synthetic-record"}]} for model in models
                    ],
                    "managed_runtimes": [
                        {"runtime_name": value, "name": "synthetic-volume"}
                        for value in sorted(runtimes)
                    ],
                }
                (state_dir / f"install-state-{runtime}.json").write_text(
                    json.dumps(state), encoding="utf-8"
                )
                settings.clear()
                main = QtWidgets.QWidget()
                self.addCleanup(main.deleteLater)
                main.project_file = "synthetic-project.ctpr"
                main.mark_project_dirty = mock.Mock()
                with (
                    mock.patch.dict(os.environ, {"COMIC_WINDOWS_RUNTIME": runtime}),
                    mock.patch.object(windows_installation, "get_repo_root", return_value=str(root)),
                    mock.patch("app.ui.settings.settings_page.QSettings", return_value=settings),
                    mock.patch("app.ui.settings.settings_page.is_gpu_available", return_value=False),
                    mock.patch("app.ui.settings.tools_page.is_gpu_available", return_value=False),
                    mock.patch.object(self, "_make_translation_memory_store", return_value=store),
                ):
                    page = self._make_page(main)
                    page.load_settings()
                    self.assertEqual(page.get_tool_selection("ocr"), crop)
                    self.assertIsNone(page.get_project_tool_selections())

                    settings.setValue("tools/ocr", spotting)
                    page.load_settings()
                    project = page.ui.project_page
                    project_combo = project.project_tool_selection_combos["ocr"]
                    self.assertIsNone(project_combo.currentData())
                    self.assertTrue(project_combo.currentText().endswith(page.get_ocr_mode_label(spotting)))
                    page.set_project_tool_selections({"ocr": spotting})
                    self.assertEqual(page.get_tool_selection("ocr"), spotting)
                    self.assertEqual(page.get_project_tool_selections(), {"ocr": spotting})
                    self.assertFalse(page.has_pending_save())
                    main.mark_project_dirty.assert_not_called()

                    assert_seal = windows_installation.assert_selected_windows_models_installed
                    if setup_bat:
                        with self.assertRaisesRegex(RuntimeError, "setup_full"):
                            assert_seal(page, "Japanese", ocr_only=True)
                    else:
                        assert_seal(page, "Japanese", ocr_only=True)

                    QtWidgets.QVBoxLayout(main).addWidget(page)
                    main.resize(760, 720)
                    main.show()
                    for section, combo in ((page.ui.tools_page, page.ui.ocr_combo), (project, project_combo)):
                        with self.subTest(control=type(section).__name__):
                            page.ui.stacked_widget.setCurrentWidget(section)
                            page.ui.content_scroll.ensureWidgetVisible(combo)
                            self._app.processEvents()
                            index = combo.findData(spotting)
                            self.assertGreaterEqual(index, 0)
                            self.assertEqual(combo.currentData(), spotting)
                            self.assertEqual(combo.currentText(), combo.itemText(index))
                            self.assertEqual(combo.model().item(index).isEnabled(), setup_bat is None)
                            self.assertEqual(section.spotting_setup_note.isHidden(), setup_bat is None)
                            if setup_bat:
                                self.assertIn(setup_bat, section.spotting_setup_note.text())

                            QtTest.QTest.keyClick(combo, QtCore.Qt.Key.Key_Up)
                            self.assertEqual(combo.currentData(), crop)
                            if combo is project_combo:
                                self.assertEqual(page.get_project_tool_selections(), {"ocr": crop})
                                main.mark_project_dirty.assert_called_once_with()
                            else:
                                page.flush_pending_save()
                                self.assertEqual(settings.value("tools/ocr"), crop)

                            combo.showPopup()
                            view = combo.view()
                            target = combo.model().index(index, combo.modelColumn())
                            view.scrollTo(target)
                            self._app.processEvents()
                            pos = view.visualRect(target).center()
                            self.assertEqual(view.indexAt(pos), target)
                            QtTest.QTest.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=pos)
                            combo.hidePopup()
                            self.assertEqual(combo.currentData(), crop if setup_bat else spotting)
                            if setup_bat is None:
                                QtTest.QTest.keyClick(combo, QtCore.Qt.Key.Key_Up)
                            QtTest.QTest.keyClick(combo, QtCore.Qt.Key.Key_Down)
                            self.assertEqual(combo.currentData() == spotting, setup_bat is None)
                    page.flush_pending_save()
                    main.hide()

    def test_project_checkpoint_preview_setting_round_trip(self) -> None:
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.setValue("project_checkpoint/enabled", False)
        settings.sync()
        page = self._make_page()

        page.load_settings()
        self.assertTrue(
            page.ui.project_checkpoint_enabled_checkbox.isChecked()
        )
        page.ui.project_checkpoint_enabled_checkbox.setChecked(False)
        page.save_settings()

        self.assertFalse(
            settings.value(
                "project_checkpoint/enabled",
                True,
                type=bool,
            )
        )
        second_page = self._make_page()
        second_page.load_settings()
        self.assertFalse(
            second_page.ui.project_checkpoint_enabled_checkbox.isChecked()
        )
        self.assertEqual(
            settings.value(
                "project_checkpoint/default_version",
                0,
                type=int,
            ),
            1,
        )

    def test_translator_selection_returns_canonical_item_data_for_localized_labels(self) -> None:
        page = self._make_page()
        page.load_settings()

        index = page.ui.translator_combo.findData("Custom Local Server(Gemma)")
        self.assertGreaterEqual(index, 0)
        page.ui.translator_combo.setItemText(index, "사용자 지정 로컬 서버(Gemma)")
        page.ui.translator_combo.setCurrentIndex(index)

        self.assertEqual(page.get_tool_selection("translator"), "Custom Local Server(Gemma)")

    def test_mask_refiner_settings_round_trip_preserves_ctd_defaults(self) -> None:
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.setValue("tools/detector", "RT-DETR-v2")
        settings.setValue("tools/inpainter", "LaMa")
        settings.setValue("tools/workflow_mode", "legacy_page_pipeline")
        settings.setValue("tools/mask_refiner_settings/mask_inpaint_mode", "rtdetr_source_ctd_lama")
        settings.setValue("tools/mask_refiner_settings/mask_refiner", "ctd")
        settings.setValue("tools/mask_refiner_settings/keep_existing_lines", True)
        settings.sync()

        page = self._make_page()
        page.load_settings()

        self.assertEqual(page.get_mask_inpaint_mode(), "rtdetr_legacy_bbox_source_lama")
        self.assertEqual(
            page.ui.tools_page.automatic_runtime_value_label.text(),
            "RT-DETR-v2 + CTD Line Protect + Source LaMa",
        )
        self.assertEqual(page.get_workflow_mode(), "legacy_page_pipeline")
        self.assertEqual(page.get_tool_selection("inpainter"), "lama_large_512px")
        self.assertEqual(page.get_mask_refiner_settings()["mask_refiner"], "ctd")
        self.assertTrue(page.get_mask_refiner_settings()["keep_existing_lines"])
        page.save_settings()
        self.assertEqual(
            settings.value("tools/workflow_mode", "", type=str),
            "legacy_page_pipeline",
        )
        self.assertEqual(
            settings.value("tools/mask_refiner_settings/mask_inpaint_mode", "", type=str),
            "rtdetr_legacy_bbox_source_lama",
        )
        self.assertEqual(
            settings.value("tools/mask_refiner_settings/mask_refiner", "", type=str),
            "ctd",
        )
        self.assertTrue(settings.value("tools/mask_refiner_settings/keep_existing_lines", False, type=bool))

    def test_notification_settings_round_trip(self) -> None:
        page = self._make_page()
        page.load_settings()

        self.assertTrue(page.ui.notifications_page.enable_completion_sound_checkbox.isChecked())
        note_labels = page.ui.notifications_page.findChildren(QtWidgets.QLabel)
        joined_notes = "\n".join(label.text() for label in note_labels)
        self.assertIn("repository music folder", joined_notes)
        page.ui.notifications_page.enable_completion_sound_checkbox.setChecked(False)
        combo = page.ui.notifications_page.completion_sound_combo
        combo.setCurrentIndex(1)
        page.ui.notifications_page.enable_ntfy_checkbox.setChecked(True)
        page.ui.notifications_page.ntfy_server_url_input.setText("https://ntfy.example.com")
        page.ui.notifications_page.ntfy_topic_input.setText("comic-translate")
        page.ui.notifications_page.ntfy_access_token_input.setText("secret-token")
        page.ui.notifications_page.ntfy_failure_checkbox.setChecked(False)
        page.ui.notifications_page.ntfy_cancelled_checkbox.setChecked(True)
        page.ui.notifications_page.ntfy_timeout_spinbox.setValue(12)
        page.save_settings()

        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        self.assertFalse(settings.value("notifications/enable_completion_sound", True, type=bool))
        self.assertEqual(settings.value("notifications/completion_sound_mode", "", type=str), "file")
        self.assertEqual(settings.value("notifications/completion_sound_file", "", type=str), "notify.wav")
        self.assertTrue(settings.value("notifications/enable_ntfy_notifications", False, type=bool))
        self.assertEqual(
            settings.value("notifications/ntfy_server_url", "", type=str),
            "https://ntfy.example.com",
        )
        self.assertEqual(
            settings.value("notifications/ntfy_topic", "", type=str),
            "comic-translate",
        )
        self.assertEqual(
            settings.value("notifications/ntfy_access_token", "", type=str),
            "secret-token",
        )
        self.assertTrue(settings.value("notifications/ntfy_send_success", False, type=bool))
        self.assertFalse(settings.value("notifications/ntfy_send_failure", True, type=bool))
        self.assertTrue(settings.value("notifications/ntfy_send_cancelled", False, type=bool))
        self.assertEqual(settings.value("notifications/ntfy_timeout_sec", 0, type=int), 12)

    def test_mangalmm_settings_round_trip(self) -> None:
        page = self._make_page()
        page.load_settings()

        self.assertEqual(page.get_tool_selection("ocr"), "paddleocr_vl")
        page.ui.mangalmm_ocr_server_url_input.setText("http://127.0.0.1:28081/v1")
        page.ui.mangalmm_ocr_max_completion_tokens_spinbox.setValue(320)
        page.ui.mangalmm_ocr_parallel_workers_spinbox.setValue(1)
        page.ui.mangalmm_ocr_request_timeout_spinbox.setValue(75)
        page.ui.mangalmm_ocr_raw_response_logging_checkbox.setChecked(True)
        page.ui.mangalmm_ocr_safe_resize_checkbox.setChecked(False)
        page.ui.mangalmm_ocr_max_pixels_spinbox.setValue(1500000)
        page.ui.mangalmm_ocr_max_long_side_spinbox.setValue(1408)
        page._set_ocr_mode("mangalmm")
        self.assertEqual(
            page.get_ocr_mode_label(),
            "MangaLMM (Experimental, Slow)",
        )
        page.save_settings()

        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        self.assertEqual(settings.value("tools/ocr", "", type=str), "mangalmm")
        self.assertEqual(settings.value("mangalmm_ocr/server_url", "", type=str), "http://127.0.0.1:28081/v1")
        self.assertEqual(settings.value("mangalmm_ocr/max_completion_tokens", 0, type=int), 320)
        self.assertEqual(settings.value("mangalmm_ocr/parallel_workers", 0, type=int), 1)
        self.assertEqual(settings.value("mangalmm_ocr/request_timeout_sec", 0, type=int), 75)
        self.assertTrue(settings.value("mangalmm_ocr/raw_response_logging", False, type=bool))
        self.assertFalse(settings.value("mangalmm_ocr/safe_resize", True, type=bool))
        self.assertEqual(settings.value("mangalmm_ocr/max_pixels", 0, type=int), 1500000)
        self.assertEqual(settings.value("mangalmm_ocr/max_long_side", 0, type=int), 1408)

    def test_legacy_optimal_plus_setting_loads_as_optimal(self) -> None:
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.setValue("tools/ocr", "best_local_plus")
        settings.sync()

        page = self._make_page()
        page.load_settings()

        combo_items = [page.ui.ocr_combo.itemText(index) for index in range(page.ui.ocr_combo.count())]
        self.assertNotIn("Optimal+ (HunyuanOCR / MangaLMM / PaddleOCR VL)", combo_items)
        self.assertEqual(page.get_tool_selection("ocr"), "best_local")
        self.assertEqual(page.get_ocr_mode_label(), "Optimal (HunyuanOCR / PaddleOCR VL)")

        page.save_settings()
        self.assertEqual(settings.value("tools/ocr", "", type=str), "best_local")

    def test_hd_strategy_defaults_to_original_and_controls_are_locked_when_performance_mode_off(self) -> None:
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.beginGroup("tools")
        settings.beginGroup("hd_strategy")
        settings.setValue("strategy", "Resize")
        settings.setValue("resize_limit", 1200)
        settings.setValue("crop_margin", 333)
        settings.setValue("crop_trigger_size", 666)
        settings.endGroup()
        settings.endGroup()
        settings.sync()

        page = self._make_page()
        page.load_settings()

        self.assertFalse(page.ui.hd_strategy_performance_mode_checkbox.isChecked())
        self.assertEqual(page.ui.inpaint_strategy_combo.currentText(), "Original")
        self.assertFalse(page.ui.inpaint_strategy_combo.isEnabled())
        self.assertFalse(page.ui.resize_spinbox.isEnabled())
        self.assertFalse(page.ui.crop_margin_spinbox.isEnabled())
        self.assertFalse(page.ui.crop_trigger_spinbox.isEnabled())
        self.assertEqual(page.ui.resize_spinbox.value(), 1200)
        self.assertEqual(page.ui.crop_margin_spinbox.value(), 333)
        self.assertEqual(page.ui.crop_trigger_spinbox.value(), 666)

    def test_hd_strategy_settings_return_only_original_when_performance_mode_off(self) -> None:
        page = self._make_page()
        page.load_settings()

        page.ui.hd_strategy_performance_mode_checkbox.setChecked(True)
        page.ui.inpaint_strategy_combo.setCurrentText("Resize")
        page.ui.resize_spinbox.setValue(1024)
        page.ui.crop_margin_spinbox.setValue(111)
        page.ui.crop_trigger_spinbox.setValue(222)
        page.ui.hd_strategy_performance_mode_checkbox.setChecked(False)

        hd_settings = page.get_hd_strategy_settings()
        self.assertEqual(hd_settings["strategy"], page.ui.tr("Original"))
        self.assertFalse(hd_settings["developer_performance_mode"])

    def test_hd_strategy_on_state_saves_hd_settings(self) -> None:
        page = self._make_page()
        page.load_settings()

        page.ui.hd_strategy_performance_mode_checkbox.setChecked(True)
        page.ui.inpaint_strategy_combo.setCurrentText("Resize")
        page.ui.resize_spinbox.setValue(1400)
        page.ui.crop_margin_spinbox.setValue(256)
        page.ui.crop_trigger_spinbox.setValue(384)
        page.save_settings()

        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        self.assertEqual(settings.value("tools/hd_strategy/developer_performance_mode", False, type=bool), True)
        self.assertEqual(settings.value("tools/hd_strategy/strategy", "", type=str), "Resize")
        self.assertEqual(settings.value("tools/hd_strategy/resize_limit", 0, type=int), 1400)
        self.assertEqual(settings.value("tools/hd_strategy/crop_margin", 0, type=int), 256)
        self.assertEqual(settings.value("tools/hd_strategy/crop_trigger_size", 0, type=int), 384)

    def test_hd_strategy_off_state_forces_original_on_save(self) -> None:
        page = self._make_page()
        page.load_settings()

        page.ui.hd_strategy_performance_mode_checkbox.setChecked(True)
        page.ui.inpaint_strategy_combo.setCurrentText("Crop")
        page.ui.resize_spinbox.setValue(1100)
        page.ui.crop_margin_spinbox.setValue(250)
        page.ui.crop_trigger_spinbox.setValue(500)
        page.save_settings()

        page.ui.hd_strategy_performance_mode_checkbox.setChecked(False)
        page.save_settings()

        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        self.assertEqual(settings.value("tools/hd_strategy/developer_performance_mode", False, type=bool), False)
        self.assertEqual(settings.value("tools/hd_strategy/strategy", "", type=str), "Original")
        self.assertEqual(settings.value("tools/hd_strategy/resize_limit", 0, type=int), 1100)
        self.assertEqual(settings.value("tools/hd_strategy/crop_margin", 0, type=int), 250)
        self.assertEqual(settings.value("tools/hd_strategy/crop_trigger_size", 0, type=int), 500)

    def test_runtime_settings_navigation_uses_titles_not_stale_indices(self) -> None:
        page = self._make_page()

        expected_titles = [
            "PaddleOCR VL Settings",
            "PaddleOCR VL Spotting Settings",
            "HunyuanOCR Settings",
            "MangaLMM (Experimental, Slow) Settings",
            "Gemma Local Server Settings",
        ]
        expected_indices = [2, 3, 4, 5, 6]
        self.assertEqual(
            [
                page.ui.nav_index_for_title(title)
                for title in expected_titles
            ],
            expected_indices,
        )

    def test_series_settings_round_trip(self) -> None:
        settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
        settings.setValue("series/queue_failure_policy", "retry")
        settings.setValue("series/retry_count", 2)
        settings.setValue("series/retry_delay_sec", 15)
        settings.setValue("series/auto_open_failed_child", False)
        settings.setValue("series/resume_from_first_incomplete", False)
        settings.setValue("series/return_to_series_after_completion", True)
        settings.sync()

        page = self._make_page()
        page.load_settings()

        series_settings = page.get_series_settings()
        self.assertEqual(series_settings["queue_failure_policy"], "retry")
        self.assertEqual(series_settings["retry_count"], 2)
        self.assertEqual(series_settings["retry_delay_sec"], 15)
        self.assertFalse(series_settings["auto_open_failed_child"])
        self.assertFalse(series_settings["resume_from_first_incomplete"])
        self.assertTrue(series_settings["return_to_series_after_completion"])

        page.save_settings()
        self.assertEqual(settings.value("series/queue_failure_policy", "", type=str), "retry")
        self.assertEqual(settings.value("series/retry_count", 0, type=int), 2)
        self.assertEqual(settings.value("series/retry_delay_sec", 0, type=int), 15)
        self.assertFalse(settings.value("series/auto_open_failed_child", True, type=bool))
        self.assertFalse(settings.value("series/resume_from_first_incomplete", True, type=bool))
        self.assertTrue(settings.value("series/return_to_series_after_completion", False, type=bool))

    def test_all_settings_includes_text_rendering_auto_max_font(self) -> None:
        page = self._make_page()
        page.load_settings()

        page.ui.min_font_spinbox.setValue(7)
        page.ui.max_font_spinbox.setValue(54)
        page.ui.auto_max_font_checkbox.setChecked(False)
        page.ui.auto_max_font_profile_combo.setCurrentIndex(
            page.ui.auto_max_font_profile_combo.findData("strong")
        )

        all_settings = page.get_all_settings()

        self.assertIn("text_rendering", all_settings)
        self.assertEqual(all_settings["text_rendering"]["min_font_size"], 7)
        self.assertEqual(all_settings["text_rendering"]["max_font_size"], 54)
        self.assertFalse(all_settings["text_rendering"]["auto_max_font_size"])
        self.assertEqual(all_settings["text_rendering"]["auto_max_font_profile"], "strong")

        page.save_settings()
        page.deleteLater()

        reloaded = self._make_page()
        reloaded.load_settings()

        self.assertEqual(reloaded.ui.min_font_spinbox.value(), 7)
        self.assertEqual(reloaded.ui.max_font_spinbox.value(), 54)
        self.assertFalse(reloaded.ui.auto_max_font_checkbox.isChecked())
        self.assertEqual(reloaded.ui.auto_max_font_profile_combo.currentData(), "strong")

    def test_translation_memory_settings_are_saved_and_reloaded(self) -> None:
        page = self._make_page()
        page.load_settings()
        panel = page.ui.user_dictionaries_page.translation_memory_panel
        panel.persistent_cache_checkbox.setChecked(False)
        panel.exact_tm_checkbox.setChecked(True)
        panel.result_cache_limit_spinbox.setValue(72_000)
        panel.candidate_limit_spinbox.setValue(7_200)

        self.assertEqual(
            page.get_translation_memory_settings(),
            {
                "persistent_cache_enabled": False,
                "exact_tm_enabled": True,
                "result_cache_limit": 72_000,
                "candidate_limit": 7_200,
            },
        )
        page.save_settings()

        reloaded = self._make_page()
        reloaded.load_settings()
        self.assertEqual(
            reloaded.get_translation_memory_settings(),
            {
                "persistent_cache_enabled": False,
                "exact_tm_enabled": True,
                "result_cache_limit": 72_000,
                "candidate_limit": 7_200,
            },
        )

    def test_paddleocr_managed_loopback_aliases_use_the_compose_endpoint(self) -> None:
        page = self._make_page()
        managed_url = "http://127.0.0.1:18000/v1/chat/completions"
        for host in ("127.0.0.1", "localhost", "[::1]", "[0:0:0:0:0:0:0:1]"):
            url = f"http://{host}:18000/v1/chat/completions"
            with self.subTest(url=url):
                page.ui.paddleocr_vl_server_url_input.setText(url)
                self.assertEqual(page.get_paddleocr_vl_settings(migrate=False)["server_url"], managed_url)

        for url in (
            "http://[::1]:18001/v1/chat/completions",
            "http://[::1]:18000/layout-parsing",
            "http://[::1]:18000/v1/chat/completions/",
            "http://[::1]:18000/v1/chat/completions?custom=1",
            "http://user@localhost:18000/v1/chat/completions",
            "https://localhost:18000/v1/chat/completions",
            "http://[::2]:18000/v1/chat/completions",
        ):
            with self.subTest(url=url):
                page.ui.paddleocr_vl_server_url_input.setText(url)
                self.assertEqual(page.get_paddleocr_vl_settings(migrate=False)["server_url"], url)

        page.ui.paddleocr_vl_server_url_input.setText("http://[::1]:18000/v1/chat/completions")
        page.save_settings()
        reloaded = self._make_page()
        reloaded.load_settings()
        self.assertEqual(reloaded.ui.paddleocr_vl_server_url_input.text(), managed_url)

    def test_paddleocr_persistent_cache_settings_are_saved_and_reloaded(self) -> None:
        page = self._make_page()
        page.load_settings()
        page.ui.paddleocr_vl_persistent_cache_checkbox.setChecked(False)
        page.ui.paddleocr_vl_persistent_cache_limit_spinbox.setValue(72_000)

        settings = page.get_paddleocr_vl_settings()
        self.assertFalse(settings["persistent_cache_enabled"])
        self.assertEqual(settings["persistent_cache_limit"], 72_000)
        page.save_settings()

        reloaded = self._make_page()
        reloaded.load_settings()
        reloaded_settings = reloaded.get_paddleocr_vl_settings()
        self.assertFalse(reloaded_settings["persistent_cache_enabled"])
        self.assertEqual(reloaded_settings["persistent_cache_limit"], 72_000)

    def test_other_managed_endpoints_use_the_compose_loopback(self) -> None:
        page = self._make_page()
        gemma_url = page.ui.credential_widgets["Custom Local Server(Gemma)_api_url"]
        cases = (
            (page.ui.paddleocr_vl_spotting_server_url_input, page.get_paddleocr_vl_spotting_settings, "server_url"),
            (page.ui.hunyuan_ocr_server_url_input, page.get_hunyuan_ocr_settings, "server_url"),
            (page.ui.mangalmm_ocr_server_url_input, page.get_mangalmm_ocr_settings, "server_url"),
            (gemma_url, lambda: page.get_credentials("Custom Local Server(Gemma)"), "api_url"),
        )
        page.load_settings()
        for widget, getter, field in cases:
            default_url = getter()[field]
            self.assertIn("127.0.0.1", default_url)
            for host in ("localhost", "[::1]", "[0:0:0:0:0:0:0:1]"):
                with self.subTest(default_url=default_url, host=host):
                    alias = default_url.replace("127.0.0.1", host)
                    widget.setText(alias)
                    self.assertEqual(getter()[field], default_url)
                    widget.setText(f"{alias}?custom=1")
                    self.assertEqual(getter()[field], f"{alias}?custom=1")

    def test_spotting_settings_are_separate_from_crop_ocr_settings(
        self,
    ) -> None:
        page = self._make_page()
        page.load_settings()
        original_crop = page.get_paddleocr_vl_settings()
        page.ui.paddleocr_vl_spotting_server_url_input.setText(
            "http://127.0.0.1:19002/v1/chat/completions"
        )
        page.ui.paddleocr_vl_spotting_max_completion_tokens_spinbox.setValue(
            3584
        )
        page.ui.paddleocr_vl_spotting_request_timeout_spinbox.setValue(420)

        self.assertEqual(
            page.get_paddleocr_vl_spotting_settings(),
            {
                "server_url": (
                    "http://127.0.0.1:19002/v1/chat/completions"
                ),
                "max_completion_tokens": 3584,
                "request_timeout_sec": 420,
            },
        )
        self.assertEqual(page.get_paddleocr_vl_settings(), original_crop)
        page.save_settings()

        reloaded = self._make_page()
        reloaded.load_settings()
        self.assertEqual(
            reloaded.get_paddleocr_vl_spotting_settings(),
            {
                "server_url": (
                    "http://127.0.0.1:19002/v1/chat/completions"
                ),
                "max_completion_tokens": 3584,
                "request_timeout_sec": 420,
            },
        )


if __name__ == "__main__":
    unittest.main()
