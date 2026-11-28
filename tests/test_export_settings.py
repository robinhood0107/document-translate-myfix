from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6 import QtCore, QtWidgets

from app.ui.settings.export_page import ExportPage
from app.ui.settings.project_page import ProjectPage
from app.ui.settings.settings_page import SettingsPage
from modules.utils.pdf_pages import normalize_pdf_import_format


class _Check:
    def __init__(self, checked: bool) -> None:
        self._checked = checked

    def isChecked(self) -> bool:
        return self._checked


class _Spin:
    def __init__(self, value: int) -> None:
        self._value = value

    def value(self) -> int:
        return self._value


class _Text:
    def __init__(self, value: str) -> None:
        self._value = value

    def text(self) -> str:
        return self._value


class _Combo:
    def __init__(self, value: str) -> None:
        self._value = value

    def currentData(self):
        return self._value


class _FakeQSettings:
    def beginGroup(self, _name: str) -> None:
        return None

    def value(self, key: str, default=None, type=None):
        if key == "project_autosave_enabled":
            return False
        return default

    def endGroup(self) -> None:
        return None


class _RecordingQSettings:
    def __init__(self) -> None:
        self.groups: list[str] = []
        self.values: dict[str, object] = {}

    def beginGroup(self, name: str) -> None:
        self.groups.append(name)

    def endGroup(self) -> None:
        self.groups.pop()

    def setValue(self, key: str, value: object) -> None:
        self.values["/".join([*self.groups, key])] = value

    def value(self, key: str, default=None, type=None):
        return self.values.get(key, default)

    def remove(self, key: str) -> None:
        self.values.pop("/".join([*self.groups, key]), None)

    def childKeys(self) -> list[str]:
        return []


class _FakePage:
    def __init__(self) -> None:
        self.ui = SimpleNamespace(
            raw_text_checkbox=_Check(True),
            translated_text_checkbox=_Check(False),
            inpainted_image_checkbox=_Check(True),
            ocr_debug_checkbox=_Check(True),
            detector_overlay_checkbox=_Check(True),
            raw_mask_checkbox=_Check(True),
            mask_overlay_checkbox=_Check(False),
            cleanup_mask_delta_checkbox=_Check(True),
            debug_metadata_checkbox=_Check(False),
            automatic_output_target_combo=_Combo("single_archive"),
            automatic_output_image_format_combo=_Combo("webp"),
            automatic_output_archive_format_combo=_Combo("zip"),
            automatic_output_archive_image_format_combo=_Combo("jpg"),
            automatic_output_archive_level_spinbox=_Spin(7),
            project_autosave_interval_spinbox=_Spin(5),
            project_autosave_folder_input=_Text(""),
        )
        self.auto_export_source_txt_checkbox = _Check(True)
        self.auto_export_source_md_checkbox = _Check(False)
        self.auto_export_translation_txt_checkbox = _Check(True)
        self.auto_export_translation_md_checkbox = _Check(False)

    def window(self):
        return self


class ExportSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_get_export_settings_includes_debug_flags(self) -> None:
        page = _FakePage()
        with mock.patch("app.ui.settings.settings_page.QSettings", return_value=_FakeQSettings()):
            with mock.patch(
                "app.ui.settings.settings_page.get_default_project_autosave_dir",
                return_value="/tmp/projects",
            ):
                settings = SettingsPage.get_export_settings(page)

        self.assertTrue(settings["export_raw_text"])
        self.assertTrue(settings["export_inpainted_image"])
        self.assertTrue(settings["export_ocr_debug"])
        self.assertTrue(settings["export_detector_overlay"])
        self.assertTrue(settings["export_raw_mask"])
        self.assertFalse(settings["export_mask_overlay"])
        self.assertTrue(settings["export_cleanup_mask_delta"])
        self.assertFalse(settings["export_debug_metadata"])
        self.assertEqual(settings["automatic_output_target"], "single_archive")
        self.assertEqual(settings["automatic_output_image_format"], "webp")
        self.assertEqual(settings["automatic_output_archive_format"], "zip")
        self.assertEqual(settings["automatic_output_archive_image_format"], "jpg")
        self.assertEqual(settings["automatic_output_archive_compression_level"], 7)
        self.assertEqual(settings["project_autosave_interval_min"], 5)
        self.assertEqual(settings["project_autosave_folder"], "/tmp/projects")
        self.assertNotIn("pdf_import_format", settings)
        self.assertTrue(settings["auto_export_source_txt"])
        self.assertFalse(settings["auto_export_source_md"])
        self.assertTrue(settings["auto_export_translation_txt"])
        self.assertFalse(settings["auto_export_translation_md"])

    def test_export_page_help_text_uses_source_named_log_folder(self) -> None:
        page = ExportPage()

        label_text = "\n".join(
            label.text() for label in page.findChildren(QtWidgets.QLabel)
        )

        self.assertIn("log_<source>_<timestamp>", label_text)
        self.assertNotIn("comic_translate_<timestamp>", label_text)

    def test_pdf_import_format_is_separate_from_export_settings(self) -> None:
        page = ProjectPage()
        combo = page.pdf_import_format_combo

        self.assertEqual(combo.itemData(0), "png")
        self.assertEqual(combo.itemData(1), "jpeg")
        self.assertEqual(
            SettingsPage.get_pdf_import_format(
                SimpleNamespace(ui=SimpleNamespace(project_page=page))
            ),
            "png",
        )
        self.assertEqual(normalize_pdf_import_format("jpeg"), "jpeg")
        for invalid in (None, "jpg", [], {}):
            self.assertEqual(normalize_pdf_import_format(invalid), "png")

    def test_save_settings_keeps_pdf_import_in_its_own_qsettings_group(self) -> None:
        qsettings = _RecordingQSettings()
        page = SimpleNamespace(
            ui=SimpleNamespace(
                value_mappings={},
                developer_mode_checkbox=_Check(False),
                save_keys_checkbox=_Check(False),
            ),
            get_all_settings=lambda: {"pdf_import": {"format": "jpeg"}},
            get_dictionary_settings=lambda: {
                "ocr_substitutions": [],
                "translation_substitutions": [],
            },
            get_credentials=lambda: {},
        )

        with mock.patch(
            "app.ui.settings.settings_page.QSettings",
            return_value=qsettings,
        ):
            SettingsPage.save_settings(page)

        self.assertEqual(qsettings.values["pdf_import/format"], "jpeg")
        self.assertNotIn("export/pdf_import/format", qsettings.values)

    def test_pdf_import_format_label_is_compiled_in_all_translations(self) -> None:
        expected = {
            "de": "PDF-Importformat:",
            "es": "Formato de importación de PDF:",
            "fr": "Format d’importation PDF :",
            "it": "Formato di importazione PDF:",
            "ja": "PDFの読み込み形式：",
            "ko": "PDF 가져오기 형식:",
            "ru": "Формат импорта PDF:",
            "tr": "PDF İçe Aktarma Biçimi:",
            "zh-CN": "PDF 导入格式：",
        }
        translations_dir = os.path.join(
            os.path.dirname(__file__),
            "..",
            "resources",
            "translations",
            "compiled",
        )

        for language, translated in expected.items():
            with self.subTest(language=language):
                translator = QtCore.QTranslator()
                path = os.path.join(translations_dir, f"ct_{language}.qm")
                self.assertTrue(translator.load(path))
                self.assertEqual(
                    translator.translate("ProjectPage", "PDF Import Format:"),
                    translated,
                )


if __name__ == "__main__":
    unittest.main()
