"""전용 자식 프로세스에는 관리된 비공개 경로와 같은 TMP/TEMP가 필요하다."""

from __future__ import annotations

import os
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

_NativeQSettings = None
_GuardedQSettings = None
_artifact_root: Path | None = None
_settings_root: Path | None = None
_active_settings_file: str | None = None
_guard_preflight_complete = False


def _normalized_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))


def _absolute_path(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def _checked_settings_path(path: str) -> str:
    if _settings_root is None:
        raise AssertionError("QSettings guard is not initialized")
    root = _normalized_path(_settings_root)
    target = _normalized_path(path)
    active = _normalized_path(_active_settings_file) if _active_settings_file else None
    try:
        inside_root = os.path.commonpath((root, target)) == root
    except ValueError:
        inside_root = False
    if (
        not inside_root
        or target != active
        or target == root
        or os.path.dirname(target) != root
        or not target.endswith(".ini")
    ):
        raise AssertionError("QSettings path is outside the synthetic test root")
    return target


def _make_qsettings_guard(native_class):
    class GuardedQSettings(native_class):
        native_constructor_calls = 0

        def __init__(self, *args, **kwargs) -> None:
            if kwargs:
                raise AssertionError("QSettings keyword constructors are forbidden")
            if args == ("ComicLabs", "ComicTranslate"):
                if _active_settings_file is None:
                    raise AssertionError("QSettings has no active synthetic file")
                path = _checked_settings_path(_active_settings_file)
            elif (
                len(args) == 2
                and isinstance(args[0], (str, os.PathLike))
                and args[1] == native_class.Format.IniFormat
            ):
                path = _checked_settings_path(os.fspath(args[0]))
            else:
                raise AssertionError("unscoped QSettings constructor is forbidden")

            type(self).native_constructor_calls += 1
            super().__init__(path, native_class.Format.IniFormat)
            if _normalized_path(self.fileName()) != path:
                raise AssertionError("QSettings did not retain the guarded synthetic path")

    return GuardedQSettings


def _reject_qsettings_constructor(*args) -> None:
    native_calls = _GuardedQSettings.native_constructor_calls
    try:
        QtCore.QSettings(*args)
    except AssertionError:
        pass
    else:
        raise AssertionError("unscoped QSettings constructor was accepted")
    if _GuardedQSettings.native_constructor_calls != native_calls:
        raise AssertionError("denied QSettings constructor reached Qt")


def _run_guard_preflight(fake_vault) -> None:
    global _guard_preflight_complete
    expected_path = _normalized_path(
        os.path.join(os.fspath(_settings_root), "guard-preflight.ini")
    )
    _restore_active_settings_file(expected_path)
    expected_path = _checked_settings_path(expected_path)
    settings = QtCore.QSettings("ComicLabs", "ComicTranslate")
    if _normalized_path(settings.fileName()) != expected_path:
        raise AssertionError("production QSettings pair escaped its synthetic file")
    settings.setValue("synthetic_probe", "neutral-probe")
    settings.sync()
    roundtrip = QtCore.QSettings(expected_path, _NativeQSettings.Format.IniFormat)
    if roundtrip.value("synthetic_probe", "", type=str) != "neutral-probe":
        raise AssertionError("synthetic QSettings roundtrip failed")

    _reject_qsettings_constructor()
    _reject_qsettings_constructor(
        expected_path,
        _NativeQSettings.Format.NativeFormat,
    )
    _reject_qsettings_constructor("OtherVendor", "OtherApplication")
    _reject_qsettings_constructor(
        os.path.join(os.path.dirname(os.fspath(_settings_root)), "outside.ini"),
        _NativeQSettings.Format.IniFormat,
    )
    _reject_qsettings_constructor(
        os.path.join(os.fspath(_settings_root), "sibling.ini"),
        _NativeQSettings.Format.IniFormat,
    )

    if QtCore.QSettings is not _GuardedQSettings:
        raise AssertionError("QtCore.QSettings guard was replaced")
    if keyring.get_keyring() is not fake_vault or keyring.core.get_keyring() is not fake_vault:
        raise AssertionError("keyring fake selection paths are not ready")
    fake_vault.set_password("synthetic-service", "synthetic-user", "neutral-probe")
    if fake_vault.get_password("synthetic-service", "synthetic-user") != "neutral-probe":
        raise AssertionError("synthetic keyring roundtrip failed")
    fake_vault.delete_password("synthetic-service", "synthetic-user")
    if fake_vault.get_password("synthetic-service", "synthetic-user") is not None:
        raise AssertionError("synthetic keyring delete failed")
    _guard_preflight_complete = True


def _restore_active_settings_file(path: str | None) -> None:
    global _active_settings_file
    _active_settings_file = path


def _cleanup_settings_root(root) -> None:
    global _active_settings_file, _settings_root
    _active_settings_file = None
    _settings_root = None
    root.cleanup()


def setUpModule() -> None:
    global CredentialVaultUnavailable, SettingsPage, read_secret, write_secret
    global QtCore, QtWidgets, keyring, tempfile
    global _NativeQSettings, _GuardedQSettings, _active_settings_file
    global _artifact_root, _settings_root
    if any(
        name == "app"
        or name.startswith("app.")
        or name == "PySide6"
        or name.startswith("PySide6.")
        or name == "keyring"
        or name.startswith("keyring.")
        for name in sys.modules
    ):
        raise RuntimeError("run this module in a fresh Python process")

    cleanup = ExitStack()
    unittest.addModuleCleanup(cleanup.close)
    from scripts import validation_artifact_harness as artifact_harness

    artifact_root_value = os.environ.get("CT_CREDENTIAL_TEST_ARTIFACT_ROOT", "")
    temp_values = (os.environ.get("TMP", ""), os.environ.get("TEMP", ""))
    if not artifact_root_value or any(not value for value in temp_values):
        raise RuntimeError("managed credential test root and TMP/TEMP are required")
    artifact_root_path = Path(artifact_root_value)
    if not artifact_root_path.is_absolute() or artifact_root_path.is_symlink():
        raise RuntimeError("managed credential test root must be absolute and canonical")
    _artifact_root = artifact_root_path.resolve(strict=True)
    if _absolute_path(artifact_root_path) != _absolute_path(_artifact_root):
        raise RuntimeError("managed credential test root must not traverse a link")
    archive_root = artifact_harness._assert_archive_root(
        artifact_harness.default_archive_root()
    )
    run_root = _artifact_root.parent
    category, family, _run_id = artifact_harness._assert_managed_run_root(
        run_root,
        archive_root,
    )
    if (
        not _artifact_root.is_dir()
        or _artifact_root.name != artifact_harness.ARTIFACT_DIRECTORY_NAME
        or category != "90-cross-cutting"
        or family != "credential-secure-storage-tests"
        or any(
            not Path(value).is_absolute()
            or _absolute_path(value) != _absolute_path(_artifact_root)
            for value in temp_values
        )
        or not (run_root / artifact_harness.MANIFEST_FILE_NAME).is_file()
    ):
        raise RuntimeError("managed credential test root failed validation")

    import tempfile

    settings_tempdir = tempfile.TemporaryDirectory(
        prefix="credential-settings-",
        dir=os.fspath(_artifact_root),
    )
    cleanup.callback(_cleanup_settings_root, settings_tempdir)
    _settings_root = Path(settings_tempdir.name).resolve(strict=True)
    if _settings_root.parent != _artifact_root:
        raise RuntimeError("synthetic settings root escaped the managed artifact root")
    _active_settings_file = os.path.join(os.fspath(_settings_root), "module-settings.ini")

    from PySide6 import QtCore, QtWidgets
    import keyring
    import keyring.core

    _NativeQSettings = QtCore.QSettings
    _GuardedQSettings = _make_qsettings_guard(_NativeQSettings)
    cleanup.enter_context(patch.object(QtCore, "QSettings", _GuardedQSettings))
    fake_vault = _FakeVault()
    cleanup.enter_context(patch.object(keyring, "get_keyring", return_value=fake_vault))
    cleanup.enter_context(patch.object(keyring.core, "get_keyring", return_value=fake_vault))
    globals().update(
        QtCore=QtCore,
        QtWidgets=QtWidgets,
        keyring=keyring,
        tempfile=tempfile,
    )
    _run_guard_preflight(fake_vault)

    from app.ui.settings.credential_vault import (
        CredentialVaultUnavailable,
        read_secret,
        write_secret,
    )
    from app.ui.settings.settings_page import SettingsPage
    settings_page_module = sys.modules["app.ui.settings.settings_page"]
    if settings_page_module.QSettings is not _GuardedQSettings:
        raise RuntimeError("settings page imported an unguarded QSettings alias")

    globals().update(
        CredentialVaultUnavailable=CredentialVaultUnavailable,
        SettingsPage=SettingsPage,
    )


class _FakeVault:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.fail_reads: set[tuple[str, str]] = set()
        self.fail_writes: set[tuple[str, str]] = set()
        self.fail_deletes: set[tuple[str, str]] = set()
        self.fail_verification: set[tuple[str, str]] = set()
        self.fail_delete_verification_once: set[tuple[str, str]] = set()
        self.fail_reads_once: set[tuple[str, str]] = set()
        self.written: set[tuple[str, str]] = set()

    def get_password(self, service: str, username: str) -> str | None:
        account = (service, username)
        if account in self.fail_reads_once:
            self.fail_reads_once.remove(account)
            raise RuntimeError("synthetic backend failure")
        if account in self.fail_reads or (
            account in self.fail_verification and account in self.written
        ):
            raise RuntimeError("synthetic backend failure")
        return self.values.get(account)

    def set_password(self, service: str, username: str, password: str) -> None:
        account = (service, username)
        if account in self.fail_writes:
            raise RuntimeError("synthetic backend failure")
        self.values[account] = password
        self.written.add(account)

    def delete_password(self, service: str, username: str) -> None:
        account = (service, username)
        if account in self.fail_deletes:
            raise RuntimeError("synthetic backend failure")
        self.values.pop(account, None)
        if account in self.fail_delete_verification_once:
            self.fail_delete_verification_once.remove(account)
            self.fail_reads_once.add(account)


_FakeVault.__module__ = "keyring.backends.Windows"
_FakeVault.__name__ = "WinVaultKeyring"
_FakeVault.__qualname__ = "WinVaultKeyring"


class CredentialSecureStorageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self) -> None:
        global _active_settings_file
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        self.settings_file = os.path.join(
            os.fspath(_settings_root),
            f"{self._testMethodName}.ini",
        )
        previous_settings_file = _active_settings_file
        _active_settings_file = self.settings_file
        cleanup.callback(_restore_active_settings_file, previous_settings_file)
        self.vault = _FakeVault()
        cleanup.enter_context(patch.object(keyring, "get_keyring", return_value=self.vault))
        cleanup.enter_context(patch.object(keyring.core, "get_keyring", return_value=self.vault))
        cleanup.enter_context(patch("app.ui.settings.settings_page.is_gpu_available", return_value=False))
        self.warning_patch = cleanup.enter_context(
            patch("app.ui.settings.settings_page.Messages.show_warning")
        )
        self.pages: list[SettingsPage] = []

    def tearDown(self) -> None:
        for page in self.pages:
            page._settings_save_timer.stop()
            page.close()

    def test_00_settings_guard_denies_unscoped_constructors(self) -> None:
        self.assertTrue(_guard_preflight_complete)
        self.assertIs(sys.modules["app.ui.settings.settings_page"].QSettings, _GuardedQSettings)

    def _settings(self) -> QtCore.QSettings:
        settings = QtCore.QSettings(
            self.settings_file,
            QtCore.QSettings.Format.IniFormat,
        )
        settings.sync()
        return settings

    def _new_page(self) -> SettingsPage:
        page = SettingsPage()
        self.pages.append(page)
        page.load_settings()
        page._settings_save_timer.stop()
        return page

    def _edit(self, page: SettingsPage, key: str, value: str) -> None:
        widget = page.ui.credential_widgets[key]
        widget.setText(value)
        widget.textEdited.emit(value)

    def _save(self, page: SettingsPage) -> None:
        page._settings_save_timer.stop()
        page.save_settings()
        page._settings_save_timer.stop()

    def _click_save_keys_off(self, page: SettingsPage, confirmed: bool = True) -> None:
        with patch.object(page, "_ask_yes_no", return_value=confirmed) as ask:
            page.ui.save_keys_checkbox.click()
        ask.assert_called_once()

    def test_save_load_uses_vault_without_writing_plaintext_and_masks_key(self) -> None:
        page = self._new_page()
        page.ui.save_keys_checkbox.click()
        self.assertTrue(self._settings().value("credentials/save_keys", False, type=bool))
        self._edit(page, "Open AI GPT_api_key", "neutral-fake-api-key")
        self._save(page)

        settings = self._settings()
        self.assertFalse(settings.contains("credentials/Open AI GPT_api_key"))
        self.assertEqual(
            self.vault.values[("ComicTranslate", "Open AI GPT/api_key")],
            "neutral-fake-api-key",
        )
        key_widget = page.ui.credential_widgets["Open AI GPT_api_key"]
        self.assertEqual(key_widget.echoMode(), QtWidgets.QLineEdit.EchoMode.Password)
        self.assertEqual(key_widget.accessibleName(), "API Key")

        reloaded = self._new_page()
        self.assertEqual(
            reloaded.get_credentials("Open AI GPT")["api_key"],
            "neutral-fake-api-key",
        )

    def test_legacy_custom_aliases_migrate_without_overwriting_canonical_values(self) -> None:
        settings = self._settings()
        settings.setValue("tools/translator", "Custom")
        settings.setValue("credentials/save_keys", True)
        settings.setValue("credentials/Custom_api_key", "legacy-custom-key")
        settings.setValue(
            "credentials/Custom Local Server(Gemma)_api_url",
            "https://gemma.example/v1",
        )
        settings.setValue(
            "credentials/Custom Local Server_api_url",
            "https://stale.example/v1",
        )
        settings.setValue("credentials/unrelated", "preserve-me")
        settings.sync()

        page = self._new_page()
        self.assertEqual(page.ui.translator_combo.currentData(), "Custom Service")
        self.assertEqual(
            page.ui.credential_widgets["Custom Local Server(Gemma)_api_url"].text(),
            "https://gemma.example/v1",
        )
        self._save(page)

        settings = self._settings()
        self.assertFalse(settings.contains("credentials/Custom_api_key"))
        self.assertFalse(settings.contains("credentials/Custom Service_api_key"))
        self.assertFalse(settings.contains("credentials/Custom Local Server(Gemma)_api_url"))
        self.assertFalse(settings.contains("credentials/Custom Local Server_api_url"))
        self.assertEqual(settings.value("credentials/unrelated"), "preserve-me")
        self.assertEqual(
            self.vault.values[("ComicTranslate", "Custom Service/api_key")],
            "legacy-custom-key",
        )
        self.assertEqual(
            self.vault.values[("ComicTranslate", "Custom Local Server(Gemma)/api_url")],
            "https://gemma.example/v1",
        )

        reloaded = self._new_page()
        self.assertEqual(reloaded.ui.translator_combo.currentData(), "Custom Service")

    def test_shared_custom_url_survives_other_consumer_copy_failure(self) -> None:
        legacy_url = "https://shared.example/v1"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.setValue("credentials/Custom_api_url", legacy_url)
        settings.sync()
        failed_account = ("ComicTranslate", "Custom Local Server(Gemma)/api_url")
        self.vault.fail_verification.add(failed_account)

        page = self._new_page()
        self.assertEqual(page.ui.credential_widgets["Custom Service_api_url"].text(), legacy_url)
        self.assertEqual(
            page.ui.credential_widgets["Custom Local Server(Gemma)_api_url"].text(),
            legacy_url,
        )
        self._save(page)

        self.assertEqual(
            self._settings().value("credentials/Custom_api_url"),
            legacy_url,
        )
        self.assertEqual(
            self.vault.values[("ComicTranslate", "Custom Service/api_url")],
            legacy_url,
        )
        reloaded = self._new_page()
        self.assertEqual(
            reloaded.ui.credential_widgets["Custom Local Server(Gemma)_api_url"].text(),
            legacy_url,
        )

    def test_shared_custom_url_does_not_resurface_for_cleared_consumer(self) -> None:
        legacy_url = "https://shared.example/v1"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.setValue("credentials/Custom_api_url", legacy_url)
        settings.sync()
        failed_account = ("ComicTranslate", "Custom Local Server(Gemma)/api_url")
        self.vault.fail_verification.add(failed_account)

        page = self._new_page()
        self._edit(page, "Custom Service_api_url", "")
        self._save(page)

        settings = self._settings()
        self.assertEqual(settings.value("credentials/Custom_api_url"), legacy_url)
        self.assertFalse(settings.contains("credentials/Custom Service_api_url"))
        reloaded = self._new_page()
        self.assertEqual(reloaded.ui.credential_widgets["Custom Service_api_url"].text(), "")
        self.assertEqual(
            reloaded.ui.credential_widgets["Custom Local Server(Gemma)_api_url"].text(),
            legacy_url,
        )

    def test_unavailable_read_preserves_existing_value_until_backend_recovers(self) -> None:
        account = ("ComicTranslate", "Open AI GPT/api_key")
        self.vault.values[account] = "stored-before-outage"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.sync()
        self.vault.fail_reads.add(account)

        page = self._new_page()
        self.assertEqual(page.get_credentials("Open AI GPT")["api_key"], "")
        self._save(page)
        self.assertEqual(self.vault.values[account], "stored-before-outage")

        self.vault.fail_reads.clear()
        self._save(page)
        self.assertEqual(
            page.get_credentials("Open AI GPT")["api_key"],
            "stored-before-outage",
        )
        self.assertTrue(self.warning_patch.called)

    def test_failed_legacy_copy_keeps_plaintext_for_retry(self) -> None:
        account = ("ComicTranslate", "Custom Service/api_key")
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.setValue("credentials/Custom Service_api_key", "legacy-value")
        settings.sync()
        self.vault.fail_verification.add(account)

        page = self._new_page()
        self.assertEqual(
            page.get_credentials("Custom Service")["api_key"],
            "legacy-value",
        )
        self._save(page)
        self.assertEqual(
            self._settings().value("credentials/Custom Service_api_key"),
            "legacy-value",
        )

        self.vault.fail_verification.clear()
        self._save(page)
        self.assertFalse(self._settings().contains("credentials/Custom Service_api_key"))
        self.assertEqual(self.vault.values[account], "legacy-value")

    def test_untrusted_backend_fails_closed_and_recovers(self) -> None:
        account = ("ComicTranslate", "Open AI GPT/api_key")

        class FileBackend(_FakeVault):
            pass

        FileBackend.__module__ = "keyring.backends.file"
        FileBackend.__name__ = "Keyring"
        FileBackend.__qualname__ = "Keyring"
        keyring.get_keyring = lambda: FileBackend()

        page = self._new_page()
        page.ui.save_keys_checkbox.setChecked(True)
        self._edit(page, "Open AI GPT_api_key", "neutral-new-key")
        self._save(page)
        self.assertFalse(self._settings().contains("credentials/Open AI GPT_api_key"))
        self.assertTrue(self.warning_patch.called)

        self.vault.values[account] = "existing-secure-key"
        keyring.get_keyring = lambda: self.vault
        self._save(page)
        self.assertEqual(self.vault.values[account], "neutral-new-key")
        self.assertEqual(
            page.get_credentials("Open AI GPT")["api_key"],
            "neutral-new-key",
        )

    def test_save_keys_opt_out_clears_owned_values_and_reopens_empty(self) -> None:
        page = self._new_page()
        page.ui.save_keys_checkbox.setChecked(True)
        self._edit(page, "Open AI GPT_api_key", "neutral-fake-api-key")
        self._save(page)
        settings = self._settings()
        settings.setValue("credentials/Custom_api_key", "legacy-neutral-key")
        settings.setValue("credentials/unrelated", "preserve-me")
        settings.sync()

        def reenter_during_confirmation(*_args, **_kwargs):
            page.save_settings()
            self.assertTrue(self.vault.values)
            return True

        with patch.object(
            page,
            "_ask_yes_no",
            side_effect=reenter_during_confirmation,
        ) as ask:
            page.ui.save_keys_checkbox.click()
        ask.assert_called_once()

        self.assertFalse(self.vault.values)
        self.assertFalse(settings.value("credentials/save_keys", True, type=bool))
        self.assertFalse(settings.contains("save_keys"))
        self.assertFalse(settings.contains("credentials/Custom_api_key"))
        self.assertEqual(settings.value("credentials/unrelated"), "preserve-me")
        self.assertEqual(self._new_page().get_credentials("Open AI GPT")["api_key"], "")

    def test_declined_and_programmatic_opt_out_preserve_saved_values(self) -> None:
        account = ("ComicTranslate", "Open AI GPT/api_key")
        self.vault.values[account] = "neutral-stored-key"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.sync()
        page = self._new_page()

        self._click_save_keys_off(page, confirmed=False)
        self.assertTrue(page.ui.save_keys_checkbox.isChecked())
        self.assertEqual(self.vault.values[account], "neutral-stored-key")

        page.ui.save_keys_checkbox.setChecked(False)
        page.save_settings()

        self.assertTrue(page.ui.save_keys_checkbox.isChecked())
        self.assertTrue(self._settings().value("credentials/save_keys", False, type=bool))
        self.assertEqual(self.vault.values[account], "neutral-stored-key")

    def test_declined_opt_out_preserves_pending_unrelated_save(self) -> None:
        account = ("ComicTranslate", "Open AI GPT/api_key")
        self.vault.values[account] = "neutral-stored-key"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.sync()
        page = self._new_page()
        page.ui.developer_mode_checkbox.setChecked(True)
        self.assertTrue(page.has_pending_save())

        self._click_save_keys_off(page, confirmed=False)

        self.assertTrue(page.has_pending_save())
        with patch.object(
            page,
            "_clear_credential_vault",
            wraps=page._clear_credential_vault,
        ) as clear_vault:
            page._flush_scheduled_settings_save()

        clear_vault.assert_not_called()
        self.assertTrue(page.ui.save_keys_checkbox.isChecked())
        self.assertTrue(self._settings().value("updates/developer_mode", False, type=bool))
        self.assertTrue(self._settings().value("credentials/save_keys", False, type=bool))
        self.assertFalse(self._settings().contains("save_keys"))
        self.assertEqual(self.vault.values[account], "neutral-stored-key")

    def test_clear_failure_reverts_opt_out_and_restores_partial_deletes(self) -> None:
        first_account = ("ComicTranslate", "Anthropic Claude/api_key")
        last_account = ("ComicTranslate", "Yandex/api_key")
        self.vault.values[first_account] = "first-stored-value"
        self.vault.values[last_account] = "last-stored-value"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.setValue("credentials/Anthropic Claude_api_key", "first-stored-value")
        settings.setValue("credentials/Yandex_api_key", "last-stored-value")
        settings.sync()
        page = self._new_page()
        self.vault.fail_deletes.add(last_account)

        self._click_save_keys_off(page)

        self.assertTrue(page.ui.save_keys_checkbox.isChecked())
        self.assertTrue(self._settings().value("credentials/save_keys", False, type=bool))
        self.assertEqual(self.vault.values[first_account], "first-stored-value")
        self.assertEqual(self.vault.values[last_account], "last-stored-value")
        self.assertTrue(self._settings().contains("credentials/Yandex_api_key"))
        self.assertTrue(self.warning_patch.called)

    def test_clear_failure_during_delete_verification_restores_current_and_prior_deletes(self) -> None:
        first_account = ("ComicTranslate", "Anthropic Claude/api_key")
        failed_account = ("ComicTranslate", "Yandex/api_key")
        self.vault.values[first_account] = "first-stored-value"
        self.vault.values[failed_account] = "last-stored-value"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.setValue("credentials/Anthropic Claude_api_key", "first-stored-value")
        settings.setValue("credentials/Yandex_api_key", "last-stored-value")
        settings.sync()
        page = self._new_page()
        self.vault.fail_delete_verification_once.add(failed_account)

        self._click_save_keys_off(page)

        self.assertTrue(page.ui.save_keys_checkbox.isChecked())
        self.assertEqual(self.vault.values[first_account], "first-stored-value")
        self.assertIn(failed_account, self.vault.values)
        self.assertEqual(self.vault.values[failed_account], "last-stored-value")
        self.assertTrue(self._settings().value("credentials/save_keys", False, type=bool))
        self.assertTrue(self.warning_patch.called)

    def test_failed_rollback_warns_saved_values_may_have_changed(self) -> None:
        deleted_account = ("ComicTranslate", "Anthropic Claude/api_key")
        failed_account = ("ComicTranslate", "Yandex/api_key")
        self.vault.values[deleted_account] = "neutral-first-value"
        self.vault.values[failed_account] = "neutral-last-value"
        settings = self._settings()
        settings.setValue("credentials/save_keys", True)
        settings.sync()
        page = self._new_page()
        self.vault.fail_deletes.add(failed_account)
        self.vault.fail_writes.add(deleted_account)

        self._click_save_keys_off(page)

        self.assertTrue(page.ui.save_keys_checkbox.isChecked())
        self.assertTrue(self._settings().value("credentials/save_keys", False, type=bool))
        self.assertFalse(self._settings().contains("save_keys"))
        self.assertNotIn(deleted_account, self.vault.values)
        self.assertEqual(self.vault.values[failed_account], "neutral-last-value")
        warning_text = self.warning_patch.call_args.args[1]
        self.assertIn("Some saved credential values may have changed", warning_text)
        self.assertNotIn("neutral-first-value", warning_text)
        self.assertNotIn("neutral-last-value", warning_text)

    def test_backend_errors_are_generic_and_never_expose_exception_text(self) -> None:
        class BrokenBackend(_FakeVault):
            def get_password(self, service: str, username: str) -> str | None:
                raise RuntimeError("synthetic-secret-backend-detail")

        BrokenBackend.__module__ = "keyring.backends.Windows"
        BrokenBackend.__name__ = "WinVaultKeyring"
        BrokenBackend.__qualname__ = "WinVaultKeyring"
        keyring.get_keyring = lambda: BrokenBackend()
        with self.assertRaises(CredentialVaultUnavailable) as raised:
            read_secret("ComicTranslate", "Open AI GPT/api_key")
        self.assertNotIn("synthetic-secret-backend-detail", str(raised.exception))

    def test_write_verifies_exact_readback(self) -> None:
        account = ("ComicTranslate", "Open AI GPT/api_key")
        self.vault.fail_verification.add(account)
        with self.assertRaises(CredentialVaultUnavailable):
            write_secret("ComicTranslate", "Open AI GPT/api_key", "neutral-fake-api-key")
        self.assertEqual(self.vault.values[account], "neutral-fake-api-key")


if __name__ == "__main__":
    unittest.main()
