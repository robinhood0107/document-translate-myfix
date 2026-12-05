import logging
import os
import shutil
import json
from dataclasses import asdict, is_dataclass
from ipaddress import IPv6Address
from typing import Mapping

from PySide6 import QtWidgets
from PySide6.QtCore import QCoreApplication, QSettings, QTimer, Qt, Signal
from PySide6.QtGui import QFont, QFontDatabase

from app.projects.project_types import PROJECT_KIND_SERIES
from modules.ocr.selection import (
    OCR_DEFAULT_LABEL,
    OCR_MODE_BEST_LOCAL,
    OCR_MODE_DEFAULT,
    OCR_MODE_GEMINI,
    OCR_MODE_GOOGLE,
    OCR_MODE_HUNYUAN,
    OCR_MODE_MANGALMM,
    OCR_MODE_MICROSOFT,
    OCR_MODE_PADDLE_VL,
    OCR_MODE_PADDLE_VL_SPOTTING,
    OCR_OPTIMAL_LABEL,
    normalize_ocr_mode,
    normalize_workflow_mode,
    STAGE_BATCHED_WORKFLOW_MODE,
)
from modules.ocr.managed_backend_policy import (
    LEGACY_VLLM_QSETTINGS_KEYS,
    MANAGED_LLAMA_CPP_MIGRATION_VERSION,
    MANAGED_LLAMA_CPP_MIGRATION_VERSION_KEY,
    MANAGED_LOCAL_INFERENCE_BACKEND,
    is_retired_vllm_backend,
)
from modules.translation.llm.custom_local_gemma import (
    DEFAULT_GEMMA_TRANSLATION_MIN_P,
    DEFAULT_GEMMA_TRANSLATION_TEMPERATURE,
    DEFAULT_GEMMA_TRANSLATION_TOP_K,
    DEFAULT_GEMMA_TRANSLATION_TOP_P,
    GEMMA_REQUEST_MODE_CONTEXTUAL_SINGLE,
    RETIRED_GEMMA_REQUEST_MODE_CONTEXTUAL_GROUPED,
)
from .settings_ui import SettingsPageUI
from .credential_vault import (
    CredentialVaultUnavailable,
    delete_secret,
    read_secret,
    write_secret,
)
from .gemma_local_server_page import GemmaLocalServerPage
from .hunyuan_ocr_page import HunyuanOCRPage
from .mangalmm_ocr_page import MangaLMMOCRPage
from .paddleocr_vl_page import PaddleOCRVLPage
from .paddleocr_vl_spotting_page import PaddleOCRVLSpottingPage
from app.ui.messages import Messages
from app.update_checker import UpdateChecker
from app.shortcuts import get_default_shortcuts
from modules.utils.device import is_gpu_available
from modules.utils.paths import get_default_project_autosave_dir, get_user_data_dir
from modules.utils.pdf_pages import normalize_pdf_import_format
from modules.utils.windows_installation import required_paddle_vl_spotting_setup_bat
from app.projects.series_state_v1 import normalize_series_settings
from modules.utils.notification_sound import (
    SYSTEM_SOUND_MODE,
    play_completion_sound,
    send_test_ntfy_notification,
)
from modules.utils.inpainting_runtime import (
    inpainter_default_settings,
    normalize_inpainter_key,
    normalized_mask_refiner_settings,
)
from modules.utils.mask_inpaint_mode import (
    DEFAULT_MASK_INPAINT_MODE,
)
from modules.utils.automatic_output import (
    DEFAULT_OUTPUT_ARCHIVE_COMPRESSION_LEVEL,
    DEFAULT_OUTPUT_ARCHIVE_FORMAT,
    DEFAULT_OUTPUT_ARCHIVE_IMAGE_FORMAT,
    DEFAULT_OUTPUT_IMAGE_FORMAT,
    DEFAULT_OUTPUT_TARGET,
    normalize_global_output_settings,
    normalize_project_output_preferences,
    resolve_automatic_output_settings,
)
from modules.utils.project_glossary import normalize_project_glossary


logger = logging.getLogger(__name__)

GEMMA_GROUPED_RETIREMENT_VERSION = 1
GEMMA_GROUPED_RETIREMENT_VERSION_KEY = (
    "gemma_local_server/grouped_retirement_version"
)
GEMMA_REQUEST_MODE_KEY = "gemma_local_server/request_mode"
GEMMA_MODEL_RETIREMENT_VERSION = 1
GEMMA_MODEL_RETIREMENT_VERSION_KEY = (
    "gemma_local_server/model_retirement_version"
)
GEMMA_RETIRED_IQ4_XS_MODEL = (
    "Gemma4-26B-A4B-Uncensored-HauhauCS-Balanced-IQ4_XS.gguf"
)
GEMMA_CREDENTIAL_MODEL_KEYS = (
    "credentials/Custom Local Server(Gemma)_model",
    "credentials/Custom Local Server_model",
    "credentials/Custom_model",
)
GEMMA_CREDENTIAL_ENDPOINT_KEYS = (
    "credentials/Custom Local Server(Gemma)_api_url",
    "credentials/Custom Local Server_api_url",
    "credentials/Custom_api_url",
)
PROJECT_CHECKPOINT_DEFAULT_VERSION = 1
PROJECT_CHECKPOINT_DEFAULT_VERSION_KEY = (
    "project_checkpoint/default_version"
)
PROJECT_CHECKPOINT_ENABLED_KEY = "project_checkpoint/enabled"
MANGALMM_FULL_PAGE_CONTRACT_VERSION = 1
MANGALMM_FULL_PAGE_CONTRACT_VERSION_KEY = (
    "mangalmm_ocr/full_page_contract_version"
)
MANGALMM_MAX_COMPLETION_TOKENS_KEY = (
    "mangalmm_ocr/max_completion_tokens"
)
MANGALMM_LEGACY_DEFAULT_MAX_COMPLETION_TOKENS = 256
PADDLE_DIRECT_TRANSPORT_MIGRATION_VERSION = 1
PADDLE_DIRECT_TRANSPORT_MIGRATION_VERSION_KEY = (
    "paddleocr_vl/direct_transport_migration_version"
)
GEMMA_SAMPLER_MIGRATION_VERSION = 2
GEMMA_SAMPLER_MIGRATION_VERSION_KEY = (
    "gemma_local_server/sampler_migration_version"
)
GEMMA_SAMPLER_KEYS = (
    ("gemma_local_server/temperature", DEFAULT_GEMMA_TRANSLATION_TEMPERATURE),
    ("gemma_local_server/top_k", DEFAULT_GEMMA_TRANSLATION_TOP_K),
    ("gemma_local_server/top_p", DEFAULT_GEMMA_TRANSLATION_TOP_P),
    ("gemma_local_server/min_p", DEFAULT_GEMMA_TRANSLATION_MIN_P),
)
PADDLE_SERVER_URL_KEY = "paddleocr_vl/server_url"
PADDLE_LEGACY_RELAY_SERVER_URL = (
    "http://127.0.0.1:28118/layout-parsing"
)


def _normalize_managed_endpoint(value: str, default_url: str) -> str:
    url = value.strip()
    suffix = default_url.removeprefix("http://127.0.0.1")
    if not url.startswith("http://") or not url.endswith(suffix):
        return url
    host = url[len("http://"):-len(suffix)]
    if host.lower() == "localhost":
        return default_url
    if host.startswith("[") and host.endswith("]"):
        try:
            if IPv6Address(host[1:-1]) == IPv6Address("::1"):
                return default_url
        except ValueError:
            pass
    return url


TEXT_RENDERING_COLOR_KEY = "text_rendering/color"
TEXT_RENDERING_OUTLINE_COLOR_KEY = "text_rendering/outline_color"
# 설정 페이지에 존재하지 않는 위젯(`color_button`/`outline_color_button`)을 읽던 버그가
# 저장할 때마다 이 두 값을 기본값으로 확정했다. 정확히 이 값일 때만 키를 지워서, 다음
# 로드가 실제 위젯(`main.block_font_color_button`)의 값을 채우게 한다.
TEXT_RENDERING_CLOBBERED_COLOR = "#000000"
TEXT_RENDERING_CLOBBERED_OUTLINE_COLOR = "#ffffff"
TEXT_RENDERING_COLOR_RECOVERY_VERSION = 1
TEXT_RENDERING_COLOR_RECOVERY_VERSION_KEY = (
    "text_rendering/color_recovery_version"
)

# 비어 있으면 "사용자가 지웠다"가 아니라 "아직 모른다"를 뜻하는 잎 키들.
# 이런 키에 빈 값을 쓰면 선택이 조용히 사라진다. `font_family` 가 그렇게 사라졌고,
# 콤보에 없는 이름이 저장돼 있으면 `translator` 도 같은 방식으로 지워진다.
# 반대로 `extra_context` 나 `completion_sound_file` 처럼 빈 값이 정당한 키는 포함하지
# 않는다 — 그쪽은 지우는 것이 사용자 의도다.
NEVER_EMPTY_SETTING_KEYS = frozenset(
    {
        "language",
        "theme",
        "workflow_mode",
        "translator",
        "ocr",
        "detector",
        "inpainter",
        "strategy",
        "font_family",
        "color",
        "outline_color",
    }
)


def should_write_setting_value(key: str, value: object) -> bool:
    """이 값을 디스크에 써도 되는지 판단한다.

    ``None`` 은 잘못된 QVariant 가 되므로 어떤 키에도 쓰지 않는다. 그 밖에는
    :data:`NEVER_EMPTY_SETTING_KEYS` 에 속한 키의 빈 값만 거부한다. 위젯이 없거나
    선택이 비어 있을 때 기본값이 디스크에 확정되는 경로를 이 한 규칙으로 막는다.
    """

    if value is None:
        return False
    if key in NEVER_EMPTY_SETTING_KEYS and not str(value).strip():
        return False
    return True


def migrate_retired_gemma_request_mode(settings: QSettings) -> bool:
    """Migrate the retired grouped mode once without touching other settings."""

    try:
        current_version = int(
            settings.value(
                GEMMA_GROUPED_RETIREMENT_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= GEMMA_GROUPED_RETIREMENT_VERSION:
        return False

    configured_mode = settings.value(
        GEMMA_REQUEST_MODE_KEY,
        GEMMA_REQUEST_MODE_CONTEXTUAL_SINGLE,
        type=str,
    )
    changed = (
        str(configured_mode or "").strip().lower()
        == RETIRED_GEMMA_REQUEST_MODE_CONTEXTUAL_GROUPED
    )
    if changed:
        settings.setValue(
            GEMMA_REQUEST_MODE_KEY,
            GEMMA_REQUEST_MODE_CONTEXTUAL_SINGLE,
        )
        logger.warning(
            "Migrated retired Gemma contextual-grouped setting to "
            "contextual-single."
        )

    settings.setValue(
        GEMMA_GROUPED_RETIREMENT_VERSION_KEY,
        GEMMA_GROUPED_RETIREMENT_VERSION,
    )
    settings.sync()
    return changed


def migrate_clobbered_text_rendering_colors(settings: QSettings) -> bool:
    """저장할 때마다 기본값으로 덮여 있던 본문 색 두 개를 1회 복구한다.

    `get_text_rendering_settings` 가 설정 페이지에 없는 위젯을 읽어, 저장이 일어날
    때마다 `color` 를 `#000000`, `outline_color` 를 `#ffffff` 로 확정했다. 그 값이
    정확히 남아 있는 경우에만 키를 지워, 다음 로드가 실제 서식 도구모음 위젯의 값을
    채우게 한다. 사용자가 진짜로 검정/흰색을 골랐다면 다음 저장이 곧바로 다시 쓴다.
    """

    try:
        current_version = int(
            settings.value(
                TEXT_RENDERING_COLOR_RECOVERY_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= TEXT_RENDERING_COLOR_RECOVERY_VERSION:
        return False

    changed = False
    for key, clobbered in (
        (TEXT_RENDERING_COLOR_KEY, TEXT_RENDERING_CLOBBERED_COLOR),
        (TEXT_RENDERING_OUTLINE_COLOR_KEY, TEXT_RENDERING_CLOBBERED_OUTLINE_COLOR),
    ):
        stored = settings.value(key, "", type=str)
        if str(stored or "").strip().lower() == clobbered:
            settings.remove(key)
            changed = True
    if changed:
        logger.warning(
            "Cleared text rendering colors that a missing-widget write had "
            "forced back to the defaults."
        )

    settings.setValue(
        TEXT_RENDERING_COLOR_RECOVERY_VERSION_KEY,
        TEXT_RENDERING_COLOR_RECOVERY_VERSION,
    )
    settings.sync()
    return changed


def migrate_retired_gemma_model(settings: QSettings) -> bool:
    """Move the retired managed IQ4_XS candidate back to the product model once."""

    try:
        current_version = int(
            settings.value(
                GEMMA_MODEL_RETIREMENT_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= GEMMA_MODEL_RETIREMENT_VERSION:
        return False

    endpoint = ""
    for key in GEMMA_CREDENTIAL_ENDPOINT_KEYS:
        candidate = str(settings.value(key, "", type=str) or "").strip()
        if candidate:
            endpoint = candidate.rstrip("/")
            break
    managed_endpoint = endpoint in {
        "",
        GemmaLocalServerPage.DEFAULT_ENDPOINT_URL.rstrip("/"),
    }

    changed = False
    if managed_endpoint:
        for key in GEMMA_CREDENTIAL_MODEL_KEYS:
            configured_model = str(
                settings.value(key, "", type=str) or ""
            ).strip()
            if configured_model != GEMMA_RETIRED_IQ4_XS_MODEL:
                continue
            settings.setValue(key, GemmaLocalServerPage.DEFAULT_MODEL)
            changed = True

    settings.setValue(
        GEMMA_MODEL_RETIREMENT_VERSION_KEY,
        GEMMA_MODEL_RETIREMENT_VERSION,
    )
    settings.sync()
    if changed:
        logger.warning(
            "Migrated retired managed Gemma IQ4_XS model to the IQ4_NL "
            "product default."
        )
    return changed


def migrate_managed_runtime_to_llamacpp(settings: QSettings) -> bool:
    """Migrate only explicit legacy vLLM backend values once."""

    try:
        current_version = int(
            settings.value(
                MANAGED_LLAMA_CPP_MIGRATION_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= MANAGED_LLAMA_CPP_MIGRATION_VERSION:
        return False

    changed_keys: list[str] = []
    for key in LEGACY_VLLM_QSETTINGS_KEYS:
        configured_backend = settings.value(key, None)
        if not is_retired_vllm_backend(configured_backend):
            continue
        settings.setValue(key, MANAGED_LOCAL_INFERENCE_BACKEND)
        changed_keys.append(key)

    settings.setValue(
        MANAGED_LLAMA_CPP_MIGRATION_VERSION_KEY,
        MANAGED_LLAMA_CPP_MIGRATION_VERSION,
    )
    settings.sync()
    if changed_keys:
        logger.warning(
            "Migrated retired managed vLLM settings to llama.cpp: %s",
            ", ".join(changed_keys),
        )
    return bool(changed_keys)


def migrate_project_checkpoint_default(settings: QSettings) -> bool:
    """Enable validated project checkpoints once, then preserve user choice."""

    try:
        current_version = int(
            settings.value(
                PROJECT_CHECKPOINT_DEFAULT_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= PROJECT_CHECKPOINT_DEFAULT_VERSION:
        return False
    settings.setValue(PROJECT_CHECKPOINT_ENABLED_KEY, True)
    settings.setValue(
        PROJECT_CHECKPOINT_DEFAULT_VERSION_KEY,
        PROJECT_CHECKPOINT_DEFAULT_VERSION,
    )
    settings.sync()
    return True


def migrate_mangalmm_full_page_contract(settings: QSettings) -> bool:
    """Raise only the retired MangaLMM token default and preserve custom values."""

    try:
        current_version = int(
            settings.value(
                MANGALMM_FULL_PAGE_CONTRACT_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= MANGALMM_FULL_PAGE_CONTRACT_VERSION:
        return False

    try:
        configured_tokens = int(
            settings.value(
                MANGALMM_MAX_COMPLETION_TOKENS_KEY,
                MangaLMMOCRPage.DEFAULT_MAX_COMPLETION_TOKENS,
                type=int,
            )
        )
    except (TypeError, ValueError):
        configured_tokens = None
    changed = (
        configured_tokens
        == MANGALMM_LEGACY_DEFAULT_MAX_COMPLETION_TOKENS
    )
    if changed:
        settings.setValue(
            MANGALMM_MAX_COMPLETION_TOKENS_KEY,
            MangaLMMOCRPage.DEFAULT_MAX_COMPLETION_TOKENS,
        )
        logger.warning(
            "Migrated the retired MangaLMM 256-token default to the "
            "4096-token full-page contract."
        )

    settings.setValue(
        MANGALMM_FULL_PAGE_CONTRACT_VERSION_KEY,
        MANGALMM_FULL_PAGE_CONTRACT_VERSION,
    )
    settings.sync()
    return changed


def migrate_paddle_crop_direct_transport(settings: QSettings) -> bool:
    """Move only the retired managed relay URL to the direct endpoint once."""

    try:
        current_version = int(
            settings.value(
                PADDLE_DIRECT_TRANSPORT_MIGRATION_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= PADDLE_DIRECT_TRANSPORT_MIGRATION_VERSION:
        return False

    configured_url = settings.value(PADDLE_SERVER_URL_KEY, None)
    changed = (
        configured_url is not None
        and str(configured_url).strip().rstrip("/")
        == PADDLE_LEGACY_RELAY_SERVER_URL
    )
    if changed:
        settings.setValue(
            PADDLE_SERVER_URL_KEY,
            PaddleOCRVLPage.DEFAULT_SERVER_URL,
        )
        logger.warning(
            "Migrated the retired managed PaddleX crop relay URL to the "
            "direct llama.cpp OCR endpoint."
        )

    settings.setValue(
        PADDLE_DIRECT_TRANSPORT_MIGRATION_VERSION_KEY,
        PADDLE_DIRECT_TRANSPORT_MIGRATION_VERSION,
    )
    settings.sync()
    return changed


def migrate_gemma_sampler_defaults(settings: QSettings) -> bool:
    """Overwrite the four Gemma sampler values with the promoted tuple exactly once.

    The promoted tuple comes from the all-478 sampler campaign, which measured
    fewer censorship, masking, and consent failures than the retired values.
    Version 1 installs are re-migrated on purpose; user edits made after the
    marker is written are preserved because the marker blocks a second pass.
    """

    try:
        current_version = int(
            settings.value(
                GEMMA_SAMPLER_MIGRATION_VERSION_KEY,
                0,
                type=int,
            )
            or 0
        )
    except (TypeError, ValueError):
        current_version = 0
    if current_version >= GEMMA_SAMPLER_MIGRATION_VERSION:
        return False

    changed = False
    for key, promoted in GEMMA_SAMPLER_KEYS:
        previous = settings.value(key, None)
        settings.setValue(key, promoted)
        if previous is None:
            continue
        try:
            if float(previous) != float(promoted):
                changed = True
        except (TypeError, ValueError):
            changed = True
    if changed:
        logger.warning(
            "Migrated Gemma sampler settings to the promoted translation tuple "
            "(temperature %s, top_k %s, top_p %s, min_p %s).",
            DEFAULT_GEMMA_TRANSLATION_TEMPERATURE,
            DEFAULT_GEMMA_TRANSLATION_TOP_K,
            DEFAULT_GEMMA_TRANSLATION_TOP_P,
            DEFAULT_GEMMA_TRANSLATION_MIN_P,
        )

    settings.setValue(
        GEMMA_SAMPLER_MIGRATION_VERSION_KEY,
        GEMMA_SAMPLER_MIGRATION_VERSION,
    )
    settings.sync()
    return changed


class SettingsPage(QtWidgets.QWidget):
    theme_changed = Signal(str)
    font_imported = Signal(str)

    TOOL_CREDENTIAL_SERVICE_MAP = {
        "Custom Service": "Custom Service",
        "Custom Local Server(Gemma)": "Custom Local Server(Gemma)",
        "Custom Local Server": "Custom Local Server(Gemma)",
        "Custom": "Custom",
        "GPT-4.1": "Open AI GPT",
        "GPT-4.1-mini": "Open AI GPT",
        "Claude-4.6-Sonnet": "Anthropic Claude",
        "Claude-4.5-Haiku": "Anthropic Claude",
        "Gemini-2.0-Flash": "Google Gemini",
        "Gemini-2.5-Pro": "Google Gemini",
        "Gemini-3.0-Flash": "Google Gemini",
        "Deepseek-v3": "Deepseek",
        "Microsoft OCR": "Microsoft Azure",
        "Microsoft Translator": "Microsoft Azure",
        "Google Cloud Vision": "Google Cloud",
        "DeepL": "DeepL",
        "Yandex": "Yandex",
    }
    CREDENTIAL_FIELDS = {
        "Custom Service": ("api_key", "api_url", "model"),
        "Custom Local Server(Gemma)": ("api_url", "model"),
        "Custom Local Server": ("api_url", "model"),
        "Custom": ("api_key", "api_url", "model"),
        "Microsoft Azure": ("api_key_ocr", "endpoint", "api_key_translator", "region_translator"),
        "Yandex": ("api_key", "folder_id"),
        "Open AI GPT": ("api_key",),
        "Anthropic Claude": ("api_key",),
        "Google Gemini": ("api_key",),
        "Google Cloud": ("api_key",),
        "Deepseek": ("api_key",),
        "DeepL": ("api_key",),
    }
    CREDENTIAL_VAULT_SERVICE = "ComicTranslate"
    CREDENTIAL_VAULT_FIELDS = frozenset(
        {"api_key", "api_key_ocr", "api_key_translator", "api_url", "endpoint"}
    )

    def __init__(self, parent=None):
        super(SettingsPage, self).__init__(parent)

        self.main_window = parent
        if self.main_window is not None and not hasattr(
            self.main_window, "project_glossary"
        ):
            self.main_window.project_glossary = []
        self.ui = SettingsPageUI(self)
        self._loading_settings = False
        self._credential_vault_unavailable: set[str] = set()
        self._credential_edited_fields: set[str] = set()
        self._credential_opt_out_confirmation_active = False
        self._save_requested_during_credential_confirmation = False
        # `load_settings` 밖에서 위젯을 채우는 구간의 깊이. 시작 시퀀스가 대표적이다.
        self._external_load_depth = 0
        self.ui.project_page.set_tool_selection_options(
            self.get_project_tool_selection_options()
        )
        self._apply_spotting_installation_readiness()
        self._sync_project_tool_global_labels()
        if self.main_window is not None and not hasattr(
            self.main_window, "project_tool_selections"
        ):
            self.main_window.project_tool_selections = None
        self.set_project_tool_selections(
            getattr(self.main_window, "project_tool_selections", None)
        )
        self.set_project_tool_selection_editor_enabled(
            bool(getattr(self.main_window, "project_file", None))
        )
        self._is_background_check = False
        self._current_language = None
        self._settings_save_timer = QTimer(self)
        self._settings_save_timer.setSingleShot(True)
        self._settings_save_timer.setInterval(250)
        self._settings_save_timer.timeout.connect(self._flush_scheduled_settings_save)

        self.update_checker = UpdateChecker()
        self.update_checker.update_available.connect(self.on_update_available)
        self.update_checker.up_to_date.connect(self.on_up_to_date)
        self.update_checker.error_occurred.connect(self.on_update_error)
        self.update_checker.download_progress.connect(self.on_download_progress)
        self.update_checker.download_finished.connect(self.on_download_finished)
        self.update_dialog = None

        self._setup_connections()

        layout = QtWidgets.QVBoxLayout()
        layout.addWidget(self.ui)
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

    def _setup_connections(self):
        self.ui.theme_combo.currentTextChanged.connect(self.on_theme_changed)
        self.ui.lang_combo.currentTextChanged.connect(self.on_language_changed)
        self.ui.font_browser.sig_files_changed.connect(self.import_font)
        self.ui.check_update_button.clicked.connect(self.check_for_updates)
        self.ui.developer_mode_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.shortcuts_page.shortcut_changed.connect(self.on_shortcut_changed)
        self.ui.translator_combo.currentTextChanged.connect(self._sync_extra_context_limit)
        self.ui.raw_text_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.translated_text_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.inpainted_image_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.ocr_debug_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.detector_overlay_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.raw_mask_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.mask_overlay_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.cleanup_mask_delta_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.debug_metadata_checkbox.stateChanged.connect(self._save_settings_if_not_loading)
        self.ui.automatic_output_target_combo.currentIndexChanged.connect(self._save_settings_if_not_loading)
        self.ui.automatic_output_image_format_combo.currentIndexChanged.connect(self._save_settings_if_not_loading)
        self.ui.automatic_output_archive_format_combo.currentIndexChanged.connect(self._save_settings_if_not_loading)
        self.ui.automatic_output_archive_image_format_combo.currentIndexChanged.connect(self._save_settings_if_not_loading)
        self.ui.automatic_output_archive_level_spinbox.valueChanged.connect(self._save_settings_if_not_loading)
        self.ui.user_dictionaries_page.changed.connect(self._save_settings_if_not_loading)
        self.ui.project_page.glossary_changed.connect(
            self._on_project_glossary_changed
        )
        self.ui.project_page.tool_selections_changed.connect(
            self._on_project_tool_selections_changed
        )
        self.ui.notifications_page.changed.connect(self._save_settings_if_not_loading)
        self.ui.series_page.changed.connect(self._save_settings_if_not_loading)
        self.ui.notifications_page.test_requested.connect(self.play_test_completion_sound)
        self.ui.notifications_page.test_ntfy_requested.connect(self.play_test_ntfy_notification)
        self.ui.save_keys_checkbox.clicked.connect(self._on_save_keys_clicked)
        self._connect_live_save_signals()
        self.ui.workflow_mode_combo.currentIndexChanged.connect(
            self._sync_project_tool_selection_status
        )
        webtoon_toggle = getattr(self.main_window, "webtoon_toggle", None)
        webtoon_toggled = getattr(webtoon_toggle, "toggled", None)
        if webtoon_toggled is not None:
            webtoon_toggled.connect(self._schedule_project_tool_selection_status)
        for name in ("manual_radio", "automatic_radio"):
            radio = getattr(self.main_window, name, None)
            toggled = getattr(radio, "toggled", None)
            if toggled is not None:
                toggled.connect(self._sync_project_tool_selection_status)
        self._sync_project_tool_selection_status()
        for tool in ("translator", "ocr"):
            self._tool_combo(tool).currentIndexChanged.connect(
                self._sync_project_tool_global_labels
            )

    def _tool_combo(self, tool_type: str):
        return {
            "translator": self.ui.translator_combo,
            "ocr": self.ui.ocr_combo,
        }[tool_type]

    def _apply_spotting_installation_readiness(self) -> None:
        setup_bat = required_paddle_vl_spotting_setup_bat()
        if setup_bat is None:
            return
        reason = QCoreApplication.translate(
            "Messages",
            "The selected OCR runtime is not installed. Run the matching setup_full BAT before starting this job.",
        )
        project_page = self.ui.project_page
        for combo, note in (
            (self.ui.ocr_combo, self.ui.tools_page.spotting_setup_note),
            (project_page.project_tool_selection_combos["ocr"], project_page.spotting_setup_note),
        ):
            index = combo.findData(OCR_MODE_PADDLE_VL_SPOTTING)
            if index < 0:
                continue
            combo.model().item(index).setEnabled(False)
            text = f"{combo.itemText(index)}\n{reason} ({setup_bat})"
            combo.setAccessibleDescription(text)
            note.setText(text)
            note.show()

    def get_project_tool_selection_options(self) -> dict[str, list[tuple[str, str]]]:
        options = {}
        for tool in ("translator", "ocr"):
            combo = self._tool_combo(tool)
            choices = []
            seen_values = set()
            for index in range(combo.count()):
                label = combo.itemText(index)
                raw = combo.itemData(index)
                value = (
                    self._normalize_ocr_mode_value(raw or label)
                    if tool == "ocr"
                    else str(raw or self.ui.value_mappings.get(label, label)).strip()
                )
                if value and value not in seen_values:
                    choices.append((value, label))
                    seen_values.add(value)
            options[tool] = choices
        return options

    def _sync_project_tool_global_labels(self, *_args) -> None:
        page = self.ui.project_page
        for tool in ("ocr", "translator"):
            page.set_global_tool_selection_label(
                tool,
                self.get_tool_display_text(tool),
            )

    def normalize_project_tool_selections(self, selections) -> dict[str, str] | None:
        if selections is None:
            return None
        if not isinstance(selections, dict):
            raise ValueError("Invalid project tool selections.")
        allowed = {
            tool: {value for value, _label in choices}
            for tool, choices in self.get_project_tool_selection_options().items()
        }
        if not set(selections) <= set(allowed) or any(
            type(value) is not str or value not in allowed[tool]
            for tool, value in selections.items()
        ):
            raise ValueError("Invalid project tool selections.")
        return dict(selections) or None

    def get_project_tool_selections(self) -> dict[str, str] | None:
        if self.main_window is None:
            return None
        return self.normalize_project_tool_selections(
            getattr(self.main_window, "project_tool_selections", None)
        )

    def set_project_tool_selections(self, selections) -> None:
        normalized = self.normalize_project_tool_selections(selections)
        self.ui.project_page.set_project_tool_selections(normalized)
        if self.main_window is not None:
            self.main_window.project_tool_selections = normalized

    def set_project_tool_selection_editor_enabled(self, enabled: bool) -> None:
        self.ui.project_page.set_tool_selection_editor_enabled(enabled)
        self._sync_project_tool_selection_status()

    def _schedule_project_tool_selection_status(self, *_args) -> None:
        QTimer.singleShot(0, self._sync_project_tool_selection_status)

    def _sync_project_tool_selection_status(self, *_args) -> None:
        page = self.ui.project_page
        manual_radio = getattr(self.main_window, "manual_radio", None)
        manual_mode = bool(
            callable(getattr(manual_radio, "isChecked", None))
            and manual_radio.isChecked()
        )
        active = not (
            not page._tool_selection_editor_enabled
            or self.main_window is None
            or bool(getattr(self.main_window, "webtoon_mode", False))
            or manual_mode
            or self.get_workflow_mode() != STAGE_BATCHED_WORKFLOW_MODE
        )
        page.set_tool_selection_status(active)

    def _on_project_tool_selections_changed(self) -> None:
        if self.main_window is None or not (
            getattr(self.main_window, "project_file", None)
            or getattr(self.main_window, "image_files", None)
        ):
            return
        selections = self.normalize_project_tool_selections(
            self.ui.project_page.project_tool_selections()
        )
        if getattr(self.main_window, "project_tool_selections", None) == selections:
            return
        self.main_window.project_tool_selections = selections
        mark_dirty = getattr(self.main_window, "mark_project_dirty", None)
        if callable(mark_dirty):
            mark_dirty()

    @property
    def _suppress_live_save(self) -> bool:
        return self._loading_settings or self._external_load_depth > 0

    def begin_external_load(self) -> None:
        """설정 페이지 위젯을 밖에서 채우는 구간을 시작한다.

        `load_settings` 는 자기 실행 동안만 자동저장을 막는다. 그런데 시작 시퀀스는
        `load_main_page_settings()` 를 **먼저** 부르고, 그쪽이 설정 페이지의 스핀박스와
        체크박스를 건드린다. 그 시점에는 아무 가드도 없어서 250 ms 타이머가 걸리고,
        `load_settings` 가 끝난 뒤에 터져서 **그 순간의 위젯 상태 그대로 전체 저장**이
        실행됐다. 로드가 위젯을 못 채운 항목은 그때 생성자 기본값이 디스크에 확정된다.
        `min_font_size` 가 25 에서 9(생성자 기본값)로 바뀐 경로가 정확히 이것이다.

        이 구간으로 시작 시퀀스 전체를 감싸고, 끝에서 대기 중인 타이머를 저장 없이
        취소한다. 앱을 켰다 끄는 것만으로 저장된 설정이 바뀌어서는 안 된다.
        """

        self._external_load_depth += 1

    def end_external_load(self) -> None:
        if self._external_load_depth <= 0:
            return
        self._external_load_depth -= 1
        if self._external_load_depth == 0:
            self._settings_save_timer.stop()

    def flush_pending_save(self) -> None:
        """대기 중인 저장이 있으면 지금 디스크에 내린다.

        250 ms 디바운스 안에서 페이지를 떠나거나 앱이 죽으면 마지막 변경이 사라진다.
        설정 페이지를 벗어나는 순간 확정하면 그 구멍이 없어진다.
        """

        if not self._settings_save_timer.isActive():
            return
        self._settings_save_timer.stop()
        if self._suppress_live_save:
            return
        self.save_settings()

    def has_pending_save(self) -> bool:
        return self._settings_save_timer.isActive()

    def _save_settings_if_not_loading(self, *_args):
        if self._credential_opt_out_confirmation_active:
            self._save_requested_during_credential_confirmation = True
            return
        if self._suppress_live_save:
            return
        self._settings_save_timer.start()

    def _set_save_keys_checked(self, checked: bool) -> None:
        checkbox = self.ui.save_keys_checkbox
        old_block = checkbox.blockSignals(True)
        checkbox.setChecked(checked)
        checkbox.blockSignals(old_block)

    def _on_save_keys_clicked(self, checked: bool) -> None:
        if self._loading_settings or self._credential_opt_out_confirmation_active:
            return

        if checked:
            self._settings_save_timer.stop()
            self.save_settings()
            return

        self._save_requested_during_credential_confirmation = (
            self._settings_save_timer.isActive()
        )
        self._settings_save_timer.stop()
        self._credential_opt_out_confirmation_active = True
        try:
            confirmed = self._ask_yes_no(
                self.tr("Turn off Save Keys?"),
                self.tr(
                    "Saved credentials in the operating-system credential store and compatible legacy settings will be deleted from this device. Continue?"
                ),
                default_yes=False,
            )
        finally:
            self._credential_opt_out_confirmation_active = False

        save_requested = self._save_requested_during_credential_confirmation
        self._save_requested_during_credential_confirmation = False
        if not confirmed:
            self._set_save_keys_checked(True)
            if save_requested:
                self._settings_save_timer.start()
            return

        self.save_settings(confirm_credential_opt_out=True)

    def _flush_scheduled_settings_save(self):
        if self._suppress_live_save:
            return
        self.save_settings()

    def _connect_live_save_signals(self):
        text_changed_widgets = [
            self.ui.extra_context,
            self.ui.project_autosave_folder_input,
            self.ui.paddleocr_vl_server_url_input,
            self.ui.paddleocr_vl_spotting_server_url_input,
            self.ui.hunyuan_ocr_server_url_input,
            self.ui.mangalmm_ocr_server_url_input,
        ]
        for widget in text_changed_widgets:
            signal = getattr(widget, "textChanged", None)
            if signal is not None:
                signal.connect(self._save_settings_if_not_loading)

        combo_widgets = [
            self.ui.theme_combo,
            self.ui.translator_combo,
            self.ui.ocr_combo,
            self.ui.workflow_mode_combo,
            self.ui.detector_combo,
            self.ui.inpainter_combo,
            self.ui.inpaint_strategy_combo,
            self.ui.inpainter_size_combo,
            self.ui.inpainter_device_combo,
            self.ui.inpainter_precision_combo,
            self.ui.auto_max_font_profile_combo,
            self.ui.project_page.pdf_import_format_combo,
        ]
        for widget in combo_widgets:
            widget.currentTextChanged.connect(self._save_settings_if_not_loading)

        checkbox_widgets = [
            self.ui.hd_strategy_performance_mode_checkbox,
            self.ui.use_gpu_checkbox,
            self.ui.image_checkbox,
            self.ui.uppercase_checkbox,
            self.ui.auto_max_font_checkbox,
            self.ui.paddleocr_vl_prettify_checkbox,
            self.ui.paddleocr_vl_visualize_checkbox,
            self.ui.paddleocr_vl_persistent_cache_checkbox,
            self.ui.project_checkpoint_enabled_checkbox,
            self.ui.hunyuan_ocr_raw_response_logging_checkbox,
            self.ui.mangalmm_ocr_raw_response_logging_checkbox,
            self.ui.mangalmm_ocr_safe_resize_checkbox,
            self.ui.gemma_raw_response_logging_checkbox,
        ]
        for widget in checkbox_widgets:
            widget.stateChanged.connect(self._save_settings_if_not_loading)

        spin_widgets = [
            self.ui.resize_spinbox,
            self.ui.crop_margin_spinbox,
            self.ui.crop_trigger_spinbox,
            self.ui.min_font_spinbox,
            self.ui.max_font_spinbox,
            self.ui.project_autosave_interval_spinbox,
            self.ui.paddleocr_vl_max_new_tokens_spinbox,
            self.ui.paddleocr_vl_parallel_workers_spinbox,
            self.ui.paddleocr_vl_persistent_cache_limit_spinbox,
            self.ui.paddleocr_vl_spotting_max_completion_tokens_spinbox,
            self.ui.paddleocr_vl_spotting_request_timeout_spinbox,
            self.ui.hunyuan_ocr_max_completion_tokens_spinbox,
            self.ui.hunyuan_ocr_parallel_workers_spinbox,
            self.ui.hunyuan_ocr_request_timeout_spinbox,
            self.ui.mangalmm_ocr_max_completion_tokens_spinbox,
            self.ui.mangalmm_ocr_parallel_workers_spinbox,
            self.ui.mangalmm_ocr_request_timeout_spinbox,
            self.ui.mangalmm_ocr_max_pixels_spinbox,
            self.ui.mangalmm_ocr_max_long_side_spinbox,
            self.ui.gemma_chunk_size_spinbox,
            self.ui.gemma_max_completion_tokens_spinbox,
            self.ui.gemma_request_timeout_spinbox,
            self.ui.gemma_temperature_spinbox,
            self.ui.gemma_top_k_spinbox,
            self.ui.gemma_top_p_spinbox,
            self.ui.gemma_min_p_spinbox,
        ]
        for widget in spin_widgets:
            widget.valueChanged.connect(self._save_settings_if_not_loading)

        for widget_key, widget in self.ui.credential_widgets.items():
            signal = getattr(widget, "textChanged", None)
            if signal is not None:
                signal.connect(self._save_settings_if_not_loading)
            edited_signal = getattr(widget, "textEdited", None)
            if edited_signal is not None:
                edited_signal.connect(
                    lambda _text, key=widget_key: self._credential_edited_fields.add(key)
                )

    def _sync_extra_context_limit(self, translator: str | None = None):
        raw_service = translator if translator is not None else self.ui.translator_combo.currentText()
        normalized = self.ui.value_mappings.get(raw_service, raw_service)
        self.ui.llms_page.set_extra_context_unlimited(normalized == "Custom")

    def on_theme_changed(self, theme: str):
        self.theme_changed.emit(theme)

    def get_language(self):
        return self.ui.lang_combo.currentText()

    def get_theme(self):
        return self.ui.theme_combo.currentText()

    def get_tool_selection(self, tool_type):
        tool_combos = {
            "translator": self.ui.translator_combo,
            "ocr": self.ui.ocr_combo,
            "inpainter": self.ui.inpainter_combo,
            "detector": self.ui.detector_combo,
        }
        combo = tool_combos[tool_type]
        if tool_type == "ocr":
            current_data = combo.currentData()
            if isinstance(current_data, str) and current_data.strip():
                return self._normalize_ocr_mode_value(current_data)
            return self._normalize_ocr_mode_value(combo.currentText())
        if tool_type == "translator":
            current_data = combo.currentData()
            if isinstance(current_data, str) and current_data.strip():
                return current_data.strip()
            return self.ui.value_mappings.get(combo.currentText(), combo.currentText())
        if tool_type == "inpainter":
            return "lama_large_512px"
        if tool_type == "detector":
            return "RT-DETR-v2"
        return combo.currentText()

    def get_mask_inpaint_mode(self) -> str:
        return DEFAULT_MASK_INPAINT_MODE

    def get_tool_display_text(self, tool_type: str) -> str:
        tool_combos = {
            "translator": self.ui.translator_combo,
            "ocr": self.ui.ocr_combo,
            "inpainter": self.ui.inpainter_combo,
            "detector": self.ui.detector_combo,
        }
        return tool_combos[tool_type].currentText()

    def get_workflow_mode(self) -> str:
        current_data = self.ui.workflow_mode_combo.currentData()
        if isinstance(current_data, str) and current_data.strip():
            return normalize_workflow_mode(current_data)
        return normalize_workflow_mode(self.ui.workflow_mode_combo.currentText())

    def _set_workflow_mode(self, raw_value: str | None) -> None:
        normalized = normalize_workflow_mode(raw_value)
        index = self.ui.workflow_mode_combo.findData(normalized)
        if index != -1:
            self.ui.workflow_mode_combo.setCurrentIndex(index)
            return
        fallback = self.ui.workflow_mode_combo.findData(STAGE_BATCHED_WORKFLOW_MODE)
        self.ui.workflow_mode_combo.setCurrentIndex(fallback if fallback != -1 else 0)

    def get_ocr_mode_label(self, mode_key: str | None = None) -> str:
        normalized = self._normalize_ocr_mode_value(mode_key or self.get_tool_selection("ocr"))
        index = self.ui.ocr_combo.findData(normalized)
        if index != -1:
            return self.ui.ocr_combo.itemText(index)
        return normalized

    def _normalized_ocr_aliases(self) -> dict[str, str]:
        return {
            self.ui.tr("Default"): OCR_MODE_DEFAULT,
            self.ui.tr(OCR_DEFAULT_LABEL): OCR_MODE_DEFAULT,
            self.ui.tr("Optimal (HunyuanOCR / PaddleOCR VL)"): OCR_MODE_BEST_LOCAL,
            self.ui.tr(OCR_OPTIMAL_LABEL): OCR_MODE_BEST_LOCAL,
            "Optimal+ (HunyuanOCR / MangaLMM / PaddleOCR VL)": OCR_MODE_BEST_LOCAL,
            self.ui.tr("Microsoft OCR"): OCR_MODE_MICROSOFT,
            self.ui.tr("Google Cloud Vision"): OCR_MODE_GOOGLE,
            self.ui.tr("Gemini-2.0-Flash"): OCR_MODE_GEMINI,
            self.ui.tr("PaddleOCR VL"): OCR_MODE_PADDLE_VL,
            self.ui.tr("PaddleOCR VL Spotting (Full Page)"): (
                OCR_MODE_PADDLE_VL_SPOTTING
            ),
            self.ui.tr("HunyuanOCR"): OCR_MODE_HUNYUAN,
            self.ui.tr("MangaLMM (Experimental, Slow)"): OCR_MODE_MANGALMM,
            self.ui.tr("MangaLMM"): OCR_MODE_MANGALMM,
        }

    def _normalize_ocr_mode_value(self, raw_value: str | None) -> str:
        raw = str(raw_value or "").strip()
        if not raw:
            return OCR_MODE_DEFAULT
        return normalize_ocr_mode(self._normalized_ocr_aliases().get(raw, raw))

    def _set_ocr_mode(self, raw_value: str | None) -> None:
        normalized = self._normalize_ocr_mode_value(raw_value)
        index = self.ui.ocr_combo.findData(normalized)
        if index != -1:
            self.ui.ocr_combo.setCurrentIndex(index)
            return
        fallback = self.ui.ocr_combo.findData(OCR_MODE_DEFAULT)
        self.ui.ocr_combo.setCurrentIndex(fallback if fallback != -1 else 0)

    def is_gpu_enabled(self):
        if not is_gpu_available():
            return False
        return self.ui.use_gpu_checkbox.isChecked()

    def get_llm_settings(self):
        return {
            "extra_context": self.ui.extra_context.toPlainText(),
            "image_input_enabled": self.ui.image_checkbox.isChecked(),
        }

    def get_project_glossary_settings(self):
        return normalize_project_glossary(
            self.ui.project_page.glossary_entries()
        )

    def set_project_glossary_settings(self, entries) -> None:
        normalized = normalize_project_glossary(entries)
        self.ui.project_page.set_glossary_entries(normalized)
        if self.main_window is not None:
            self.main_window.project_glossary = normalized

    def set_project_glossary_editor_enabled(self, enabled: bool) -> None:
        self.ui.project_page.set_glossary_editor_enabled(enabled)

    def has_unpersisted_project_glossary_draft(self) -> bool:
        return self.ui.project_page.has_unpersisted_glossary_draft()

    def _on_project_glossary_changed(self) -> None:
        page = self.ui.project_page
        try:
            normalized = normalize_project_glossary(page.glossary_entries())
        except ValueError:
            page.set_glossary_validation_error(True)
            return
        page.set_glossary_validation_error(False)
        if self.main_window is None:
            return
        if getattr(self.main_window, "project_kind", None) == PROJECT_KIND_SERIES:
            series_controller = getattr(self.main_window, "series_ctrl", None)
            is_child_active = getattr(
                series_controller,
                "is_child_project_active",
                None,
            )
            if not callable(is_child_active) or not is_child_active():
                return
        if getattr(self.main_window, "project_glossary", []) == normalized:
            return
        self.main_window.project_glossary = normalized
        mark_dirty = getattr(self.main_window, "mark_project_dirty", None)
        if callable(mark_dirty):
            mark_dirty()

    def get_paddleocr_vl_settings(self, *, migrate: bool = True):
        if migrate:
            persisted_settings = QSettings("ComicLabs", "ComicTranslate")
            migrate_paddle_crop_direct_transport(persisted_settings)
        default_url = PaddleOCRVLPage.DEFAULT_SERVER_URL
        server_url = _normalize_managed_endpoint(
            self.ui.paddleocr_vl_server_url_input.text(), default_url
        ) or default_url

        return {
            "server_url": server_url,
            "prettify_markdown": self.ui.paddleocr_vl_prettify_checkbox.isChecked(),
            "visualize": self.ui.paddleocr_vl_visualize_checkbox.isChecked(),
            "max_new_tokens": int(self.ui.paddleocr_vl_max_new_tokens_spinbox.value()),
            "parallel_workers": int(self.ui.paddleocr_vl_parallel_workers_spinbox.value()),
            "persistent_cache_enabled": self.ui.paddleocr_vl_persistent_cache_checkbox.isChecked(),
            "persistent_cache_limit": int(
                self.ui.paddleocr_vl_persistent_cache_limit_spinbox.value()
            ),
        }

    def get_project_checkpoint_settings(self):
        return {
            "enabled": bool(
                self.ui.project_checkpoint_enabled_checkbox.isChecked()
            ),
        }

    def get_paddleocr_vl_spotting_settings(self):
        default_url = PaddleOCRVLSpottingPage.DEFAULT_SERVER_URL
        server_url = _normalize_managed_endpoint(
            self.ui.paddleocr_vl_spotting_server_url_input.text(), default_url
        ) or default_url
        return {
            "server_url": server_url,
            "max_completion_tokens": int(
                self.ui
                .paddleocr_vl_spotting_max_completion_tokens_spinbox
                .value()
            ),
            "request_timeout_sec": int(
                self.ui
                .paddleocr_vl_spotting_request_timeout_spinbox
                .value()
            ),
        }

    def get_gemma_local_server_settings(self, *, migrate: bool = True):
        persisted_settings = QSettings("ComicLabs", "ComicTranslate")
        if migrate:
            migrate_retired_gemma_request_mode(persisted_settings)
        return {
            "chunk_size": int(self.ui.gemma_chunk_size_spinbox.value()),
            "max_completion_tokens": int(self.ui.gemma_max_completion_tokens_spinbox.value()),
            "request_timeout_sec": int(self.ui.gemma_request_timeout_spinbox.value()),
            "temperature": float(self.ui.gemma_temperature_spinbox.value()),
            "top_k": int(self.ui.gemma_top_k_spinbox.value()),
            "top_p": float(self.ui.gemma_top_p_spinbox.value()),
            "min_p": float(self.ui.gemma_min_p_spinbox.value()),
            "raw_response_logging": self.ui.gemma_raw_response_logging_checkbox.isChecked(),
            "request_mode": persisted_settings.value(
                GEMMA_REQUEST_MODE_KEY,
                GemmaLocalServerPage.DEFAULT_REQUEST_MODE,
                type=str,
            ),
        }

    def get_hunyuan_ocr_settings(self):
        default_url = HunyuanOCRPage.DEFAULT_SERVER_URL
        server_url = _normalize_managed_endpoint(
            self.ui.hunyuan_ocr_server_url_input.text(), default_url
        ) or default_url

        return {
            "server_url": server_url,
            "max_completion_tokens": int(self.ui.hunyuan_ocr_max_completion_tokens_spinbox.value()),
            "parallel_workers": int(self.ui.hunyuan_ocr_parallel_workers_spinbox.value()),
            "request_timeout_sec": int(self.ui.hunyuan_ocr_request_timeout_spinbox.value()),
            "raw_response_logging": self.ui.hunyuan_ocr_raw_response_logging_checkbox.isChecked(),
        }

    def get_mangalmm_ocr_settings(self):
        default_url = MangaLMMOCRPage.DEFAULT_SERVER_URL
        server_url = _normalize_managed_endpoint(
            self.ui.mangalmm_ocr_server_url_input.text(), default_url
        ) or default_url

        return {
            "server_url": server_url,
            "max_completion_tokens": int(self.ui.mangalmm_ocr_max_completion_tokens_spinbox.value()),
            "parallel_workers": int(self.ui.mangalmm_ocr_parallel_workers_spinbox.value()),
            "request_timeout_sec": int(self.ui.mangalmm_ocr_request_timeout_spinbox.value()),
            "raw_response_logging": self.ui.mangalmm_ocr_raw_response_logging_checkbox.isChecked(),
            "safe_resize": self.ui.mangalmm_ocr_safe_resize_checkbox.isChecked(),
            "max_pixels": int(self.ui.mangalmm_ocr_max_pixels_spinbox.value()),
            "max_long_side": int(self.ui.mangalmm_ocr_max_long_side_spinbox.value()),
        }

    def get_ocr_generic_settings(self):
        settings = {
            "manga_expansion_percentage": 7,
            "crop_padding_ratio": 0.05,
            "ppocr_retry_crop_ratio_x": 0.06,
            "ppocr_retry_crop_ratio_y": 0.10,
        }
        benchmark_overlay = getattr(self, "_benchmark_ocr_generic_settings", None)
        if isinstance(benchmark_overlay, dict):
            settings.update(benchmark_overlay)
        return settings

    def get_mask_refiner_settings(self):
        settings = QSettings("ComicLabs", "ComicTranslate")
        settings.beginGroup("tools")
        settings.beginGroup("mask_refiner_settings")
        persisted = {
            "mask_refiner": settings.value("mask_refiner", "", type=str),
            "mask_inpaint_mode": settings.value("mask_inpaint_mode", "", type=str),
            "keep_existing_lines": settings.value("keep_existing_lines", True, type=bool),
            "ctd_detect_size": settings.value("ctd_detect_size", 1280, type=int),
            "ctd_det_rearrange_max_batches": settings.value("ctd_det_rearrange_max_batches", 4, type=int),
            "ctd_device": settings.value("ctd_device", "cuda", type=str),
            "ctd_font_size_multiplier": settings.value("ctd_font_size_multiplier", 1.0, type=float),
            "ctd_font_size_max": settings.value("ctd_font_size_max", -1, type=int),
            "ctd_font_size_min": settings.value("ctd_font_size_min", -1, type=int),
            "ctd_mask_dilate_size": settings.value("ctd_mask_dilate_size", 2, type=int),
            "final_mask_dilate_size": settings.value("final_mask_dilate_size", 8, type=int),
        }
        settings.endGroup()
        settings.endGroup()

        runtime_settings = {
            "mask_inpaint_mode": self.get_mask_inpaint_mode(),
        }
        benchmark_overlay = getattr(self, "_benchmark_mask_refiner_settings", None)
        if isinstance(benchmark_overlay, dict):
            runtime_settings.update(benchmark_overlay)
        persisted.update(runtime_settings)
        return normalized_mask_refiner_settings(persisted)

    def get_inpainter_runtime_settings(self, inpainter_key: str | None = None):
        normalized = normalize_inpainter_key(inpainter_key or self.get_tool_selection("inpainter"))
        defaults = inpainter_default_settings(normalized)
        runtime = {
            "backend": defaults.get("backend", "torch"),
            "device": self.ui.inpainter_device_combo.currentText() or defaults.get("device", "cuda"),
            "inpaint_size": int(self.ui.inpainter_size_combo.currentText() or defaults.get("inpaint_size", 2048)),
            "precision": self.ui.inpainter_precision_combo.currentText() or defaults.get("precision", "fp32"),
        }
        if normalized != "lama_large_512px":
            runtime["precision"] = defaults.get("precision", "fp32")
        return runtime

    def get_export_settings(self):
        owner = self.window()
        title_bar = getattr(owner, "title_bar", None)
        settings = QSettings("ComicLabs", "ComicTranslate")
        settings.beginGroup("export")
        persisted_autosave_enabled = settings.value("project_autosave_enabled", False, type=bool)
        settings.endGroup()
        if title_bar is not None:
            autosave_enabled = bool(title_bar.autosave_switch.isChecked())
        else:
            autosave_enabled = bool(persisted_autosave_enabled)
        autosave_folder = self.ui.project_autosave_folder_input.text().strip()
        if not autosave_folder:
            autosave_folder = get_default_project_autosave_dir()
        auto_export_source_txt = bool(
            getattr(owner, "auto_export_source_txt_checkbox", None)
            and owner.auto_export_source_txt_checkbox.isChecked()
        )
        auto_export_source_md = bool(
            getattr(owner, "auto_export_source_md_checkbox", None)
            and owner.auto_export_source_md_checkbox.isChecked()
        )
        auto_export_translation_txt = bool(
            getattr(owner, "auto_export_translation_txt_checkbox", None)
            and owner.auto_export_translation_txt_checkbox.isChecked()
        )
        auto_export_translation_md = bool(
            getattr(owner, "auto_export_translation_md_checkbox", None)
            and owner.auto_export_translation_md_checkbox.isChecked()
        )
        return {
            "export_raw_text": self.ui.raw_text_checkbox.isChecked(),
            "export_translated_text": self.ui.translated_text_checkbox.isChecked(),
            "export_inpainted_image": self.ui.inpainted_image_checkbox.isChecked(),
            "export_ocr_debug": self.ui.ocr_debug_checkbox.isChecked(),
            "export_detector_overlay": self.ui.detector_overlay_checkbox.isChecked(),
            "export_raw_mask": self.ui.raw_mask_checkbox.isChecked(),
            "export_mask_overlay": self.ui.mask_overlay_checkbox.isChecked(),
            "export_cleanup_mask_delta": self.ui.cleanup_mask_delta_checkbox.isChecked(),
            "export_debug_metadata": self.ui.debug_metadata_checkbox.isChecked(),
            "automatic_output_target": str(
                self.ui.automatic_output_target_combo.currentData() or DEFAULT_OUTPUT_TARGET
            ),
            "automatic_output_image_format": str(
                self.ui.automatic_output_image_format_combo.currentData() or DEFAULT_OUTPUT_IMAGE_FORMAT
            ),
            "automatic_output_archive_format": str(
                self.ui.automatic_output_archive_format_combo.currentData() or DEFAULT_OUTPUT_ARCHIVE_FORMAT
            ),
            "automatic_output_archive_image_format": str(
                self.ui.automatic_output_archive_image_format_combo.currentData()
                or DEFAULT_OUTPUT_ARCHIVE_IMAGE_FORMAT
            ),
            "automatic_output_archive_compression_level": int(
                self.ui.automatic_output_archive_level_spinbox.value()
            ),
            "project_autosave_enabled": autosave_enabled,
            "project_autosave_interval_min": int(self.ui.project_autosave_interval_spinbox.value()),
            "project_autosave_folder": autosave_folder,
            "auto_export_source_txt": auto_export_source_txt,
            "auto_export_source_md": auto_export_source_md,
            "auto_export_translation_txt": auto_export_translation_txt,
            "auto_export_translation_md": auto_export_translation_md,
        }

    def get_pdf_import_format(self) -> str:
        return normalize_pdf_import_format(
            self.ui.project_page.pdf_import_format_combo.currentData()
        )

    def get_series_settings(self) -> dict[str, object]:
        return normalize_series_settings(self.ui.series_page.get_settings())

    def get_resolved_automatic_output_settings(
        self,
        project_preferences: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        project = normalize_project_output_preferences(project_preferences)
        return resolve_automatic_output_settings(self.get_export_settings(), project)

    def get_dictionary_settings(self) -> dict[str, list[dict]]:
        return {
            "ocr_substitutions": self.ui.user_dictionaries_page.get_ocr_rules(),
            "translation_substitutions": self.ui.user_dictionaries_page.get_translation_rules(),
        }

    def get_notification_settings(self) -> dict[str, object]:
        return self.ui.notifications_page.get_notification_settings()

    def get_ocr_result_dictionary_rules(self) -> list[dict]:
        return self.get_dictionary_settings()["ocr_substitutions"]

    def get_translation_result_dictionary_rules(self) -> list[dict]:
        return self.get_dictionary_settings()["translation_substitutions"]

    def get_translation_memory_settings(self) -> dict[str, object]:
        return self.ui.user_dictionaries_page.get_translation_memory_settings()

    def _normalize_service_name(self, raw_service: str) -> str:
        normalized = self.ui.value_mappings.get(raw_service, raw_service)
        return self.TOOL_CREDENTIAL_SERVICE_MAP.get(normalized, normalized)

    def _resolve_legacy_custom_translator(self) -> str:
        settings = QSettings("ComicLabs", "ComicTranslate")
        if settings.value("credentials/save_keys", False, type=bool):
            try:
                legacy_api_key = read_secret(
                    self.CREDENTIAL_VAULT_SERVICE,
                    "Custom Service/api_key",
                )
            except CredentialVaultUnavailable:
                self._credential_vault_unavailable.add("Custom Service_api_key")
                legacy_api_key = None
            if legacy_api_key:
                return "Custom Service"

        legacy_api_key = settings.value("credentials/Custom Service_api_key", "", type=str).strip()
        if not legacy_api_key:
            legacy_api_key = settings.value("credentials/Custom_api_key", "", type=str).strip()
        return "Custom Service" if legacy_api_key else "Custom Local Server(Gemma)"

    def _load_credential_value(
        self,
        settings: QSettings,
        service_name: str,
        field: str,
        save_keys: bool,
    ) -> str:
        if service_name == "Custom Local Server(Gemma)" and field in ("api_url", "model"):
            default_value = (
                GemmaLocalServerPage.DEFAULT_ENDPOINT_URL
                if field == "api_url"
                else GemmaLocalServerPage.DEFAULT_MODEL
            )
            if not save_keys:
                return default_value

        if not save_keys:
            return ""

        service_name = self._normalize_service_name(service_name)
        widget_key = f"{service_name}_{field}"
        if field in self.CREDENTIAL_VAULT_FIELDS:
            try:
                value = read_secret(
                    self.CREDENTIAL_VAULT_SERVICE,
                    f"{service_name}/{field}",
                )
            except CredentialVaultUnavailable:
                self._credential_vault_unavailable.add(widget_key)
            else:
                if value is not None:
                    return value

        for key in self._legacy_credential_keys(service_name, field):
            value = settings.value(key, "", type=str)
            if value:
                return value
        if service_name == "Custom Local Server(Gemma)" and field in ("api_url", "model"):
            return default_value
        return ""

    @staticmethod
    def _legacy_credential_keys(service_name: str, field: str) -> tuple[str, ...]:
        keys = [f"{service_name}_{field}"]
        if service_name == "Custom Service" and field in ("api_key", "api_url", "model"):
            keys.append(f"Custom_{field}")
        elif service_name == "Custom Local Server(Gemma)" and field in ("api_url", "model"):
            keys.extend((f"Custom Local Server_{field}", f"Custom_{field}"))
        return tuple(keys)

    def _credential_vault_targets(self) -> set[tuple[str, str]]:
        return {
            (self._normalize_service_name(service), field)
            for service, fields in self.CREDENTIAL_FIELDS.items()
            for field in fields
            if field in self.CREDENTIAL_VAULT_FIELDS
        }

    def _clear_credential_vault(self) -> bool:
        targets = self._credential_vault_targets()
        saved = {}
        try:
            for service, field in sorted(targets):
                value = read_secret(
                    self.CREDENTIAL_VAULT_SERVICE,
                    f"{service}/{field}",
                )
                if value is not None:
                    saved[(service, field)] = value
        except CredentialVaultUnavailable:
            return False

        deleted = []
        for service, field in sorted(targets):
            try:
                delete_secret(
                    self.CREDENTIAL_VAULT_SERVICE,
                    f"{service}/{field}",
                )
                deleted.append((service, field))
            except CredentialVaultUnavailable:
                for restored_service, restored_field in (*deleted, (service, field)):
                    value = saved.get((restored_service, restored_field))
                    if value is not None:
                        try:
                            write_secret(
                                self.CREDENTIAL_VAULT_SERVICE,
                                f"{restored_service}/{restored_field}",
                                value,
                            )
                        except CredentialVaultUnavailable:
                            pass
                return False
        return True

    def _remove_legacy_credential_values(
        self,
        settings,
        service: str,
        field: str,
        preserve_shared_api_url: bool = False,
    ) -> None:
        keys = self._legacy_credential_keys(service, field)
        if (
            preserve_shared_api_url
            and field == "api_url"
            and service in ("Custom Service", "Custom Local Server(Gemma)")
        ):
            keys = tuple(key for key in keys if key != "Custom_api_url")
        try:
            changed = False
            for key in keys:
                if settings.contains(key):
                    settings.remove(key)
                    changed = True
            if changed:
                settings.sync()
            if any(settings.contains(key) for key in keys) or (
                preserve_shared_api_url
                and not settings.contains("Custom_api_url")
            ):
                raise CredentialVaultUnavailable
        except Exception:
            raise CredentialVaultUnavailable from None

    def _save_credentials(
        self,
        settings,
        credentials,
        save_keys: bool,
        *,
        allow_opt_out: bool = False,
    ) -> bool:
        if not save_keys:
            was_saving_keys = settings.value("save_keys", False, type=bool)
            if not was_saving_keys:
                settings.setValue("save_keys", False)
                return True
            if not allow_opt_out:
                return False
            if not self._clear_credential_vault():
                return False

            legacy_keys = {
                key
                for service, fields in self.CREDENTIAL_FIELDS.items()
                for field in fields
                for key in self._legacy_credential_keys(
                    self._normalize_service_name(service),
                    field,
                )
            }
            legacy_values = {}
            try:
                for key in legacy_keys:
                    if settings.contains(key):
                        legacy_values[key] = settings.value(key)
                for key in legacy_keys:
                    settings.remove(key)
                settings.setValue("save_keys", False)
                settings.sync()
                if (
                    settings.status() != QSettings.Status.NoError
                    or any(settings.contains(key) for key in legacy_keys)
                    or settings.value("save_keys", True, type=bool)
                ):
                    raise CredentialVaultUnavailable
            except Exception:
                for key, value in legacy_values.items():
                    try:
                        settings.setValue(key, value)
                    except Exception:
                        pass
                try:
                    settings.setValue("save_keys", True)
                    settings.sync()
                except Exception:
                    pass
                return False
            return True

        shared_api_url_services = ("Custom Service", "Custom Local Server(Gemma)")
        pending_shared_api_url = set()
        if settings.value("Custom_api_url", "", type=str):
            for service in shared_api_url_services:
                keys = self._legacy_credential_keys(service, "api_url")
                if not any(settings.value(key, "", type=str) for key in keys[:-1]):
                    pending_shared_api_url.add(service)
        handled_shared_api_url = set()

        for raw_service, credential in credentials.items():
            service = self._normalize_service_name(raw_service)
            for field in self.CREDENTIAL_FIELDS.get(service, ("api_key",)):
                value = credential.get(field)
                if value is None:
                    continue
                widget_key = f"{service}_{field}"
                if field not in self.CREDENTIAL_VAULT_FIELDS:
                    settings.setValue(widget_key, value)
                    continue

                edited = widget_key in self._credential_edited_fields
                preserve_shared_api_url = (
                    field == "api_url"
                    and service in shared_api_url_services
                    and bool(
                        pending_shared_api_url
                        - handled_shared_api_url
                        - {service}
                    )
                )
                if widget_key in self._credential_vault_unavailable and not edited:
                    try:
                        current = read_secret(
                            self.CREDENTIAL_VAULT_SERVICE,
                            f"{service}/{field}",
                        )
                    except CredentialVaultUnavailable:
                        continue
                    if current is not None:
                        if value != current:
                            widget = self.ui.credential_widgets.get(widget_key)
                            if widget is not None:
                                widget.setText(current)
                        try:
                            self._remove_legacy_credential_values(
                                settings,
                                service,
                                field,
                                preserve_shared_api_url,
                            )
                        except CredentialVaultUnavailable:
                            self._credential_vault_unavailable.add(widget_key)
                            continue
                        if service in pending_shared_api_url:
                            handled_shared_api_url.add(service)
                        self._credential_vault_unavailable.discard(widget_key)
                        continue

                if not value and not edited:
                    if service in pending_shared_api_url and field == "api_url":
                        handled_shared_api_url.add(service)
                    continue
                try:
                    if value:
                        write_secret(
                            self.CREDENTIAL_VAULT_SERVICE,
                            f"{service}/{field}",
                            value,
                        )
                    elif edited and preserve_shared_api_url:
                        write_secret(
                            self.CREDENTIAL_VAULT_SERVICE,
                            f"{service}/{field}",
                            "",
                        )
                    else:
                        delete_secret(
                            self.CREDENTIAL_VAULT_SERVICE,
                            f"{service}/{field}",
                        )
                    self._remove_legacy_credential_values(
                        settings,
                        service,
                        field,
                        preserve_shared_api_url,
                    )
                except CredentialVaultUnavailable:
                    self._credential_vault_unavailable.add(widget_key)
                    continue
                if service in pending_shared_api_url and field == "api_url":
                    handled_shared_api_url.add(service)
                self._credential_vault_unavailable.discard(widget_key)
                self._credential_edited_fields.discard(widget_key)

        settings.setValue("save_keys", True)
        return True

    def _show_credential_vault_warning(self) -> None:
        Messages.show_warning(
            self,
            self.tr("Secure credential storage did not finish. Check the operating-system credential store and try again."),
            duration=5,
            closable=True,
            source="settings",
        )

    def _show_credential_opt_out_warning(self) -> None:
        Messages.show_warning(
            self,
            self.tr(
                "Some saved credential values may have changed. The application could not confirm that all saved credentials were cleared. Review your saved credentials before continuing."
            ),
            duration=5,
            closable=True,
            source="settings",
        )

    def get_credentials(self, service: str = ""):
        save_keys = self.ui.save_keys_checkbox.isChecked()

        def _text_or_none(widget_key):
            widget = self.ui.credential_widgets.get(widget_key)
            return widget.text() if widget is not None else None

        if service:
            normalized = self._normalize_service_name(service)
            creds = {"save_key": save_keys}
            for field in self.CREDENTIAL_FIELDS.get(normalized, ("api_key",)):
                creds[field] = _text_or_none(f"{normalized}_{field}")
            if normalized == "Custom Local Server(Gemma)" and creds.get("api_url"):
                creds["api_url"] = _normalize_managed_endpoint(
                    creds["api_url"], GemmaLocalServerPage.DEFAULT_ENDPOINT_URL
                )
            return creds

        return {service_name: self.get_credentials(service_name) for service_name in self.ui.credential_services}

    def get_hd_strategy_settings(self):
        # 예전에는 활성 전략의 키만 저장했다. Resize↔Crop 을 오가면 반대편 값이 낡은
        # 채로 남아, 전략을 되돌렸을 때 사용자가 마지막에 맞춘 값이 아니라 예전 값이
        # 돌아왔다. 세 값을 항상 함께 저장한다 — 읽는 쪽은 그대로 전략별로 골라 쓴다.
        strategy = self.ui.inpaint_strategy_combo.currentText()
        if not self.ui.hd_strategy_performance_mode_checkbox.isChecked():
            strategy = self.ui.tr("Original")

        return {
            "strategy": strategy,
            "resize_limit": self.ui.resize_spinbox.value(),
            "crop_margin": self.ui.crop_margin_spinbox.value(),
            "crop_trigger_size": self.ui.crop_trigger_spinbox.value(),
            "developer_performance_mode": bool(
                self.ui.hd_strategy_performance_mode_checkbox.isChecked()
            ),
        }

    @staticmethod
    def _selected_color_name(widget) -> str:
        """위젯이 실제로 들고 있는 색. 알 수 없으면 빈 문자열."""

        value = widget.property("selected_color") if widget is not None else None
        return str(value or "").strip()

    def _color_button(self, attribute: str):
        """본문 색 버튼을 실제 소유자인 메인 윈도우에서 찾는다.

        예전에는 `self.ui` 에서 `color_button` / `outline_color_button` 을 찾았는데
        설정 페이지 UI 에는 그런 속성이 없다. `getattr` 이 `None` 을 돌려주고
        기본값으로 떨어져, **저장할 때마다** 사용자가 고른 색이 검정/흰색으로
        되돌아갔다. 진짜 위젯은 메인 윈도우의 서식 도구모음에 있다.
        """

        owner = self.window()
        return getattr(owner, attribute, None)

    def get_text_rendering_settings(self) -> dict[str, object]:
        settings: dict[str, object] = {
            "min_font_size": int(self.ui.min_font_spinbox.value()),
            "max_font_size": int(self.ui.max_font_spinbox.value()),
            "auto_max_font_size": bool(self.ui.auto_max_font_checkbox.isChecked()),
            "auto_max_font_profile": str(
                self.ui.auto_max_font_profile_combo.currentData() or "current"
            ),
            "upper_case": bool(self.ui.uppercase_checkbox.isChecked()),
        }

        # 색은 읽을 수 있을 때만 넣는다. 읽지 못했다면 저장된 값을 그대로 두는 것이
        # 기본값으로 덮는 것보다 언제나 옳다.
        color = self._selected_color_name(
            self._color_button("block_font_color_button")
        )
        if color:
            settings["color"] = color
        outline_color = self._selected_color_name(
            self._color_button("outline_font_color_button")
        )
        if outline_color:
            settings["outline_color"] = outline_color
        return settings

    def get_all_settings(self):
        checkpoint_checkbox = getattr(
            self.ui,
            "project_checkpoint_enabled_checkbox",
            None,
        )
        return {
            "language": self.get_language(),
            "theme": self.get_theme(),
            "tools": {
                "workflow_mode": self.get_workflow_mode(),
                "translator": self.get_tool_selection("translator"),
                "ocr": self.get_tool_selection("ocr"),
                "detector": self.get_tool_selection("detector"),
                "inpainter": self.get_tool_selection("inpainter"),
                "use_gpu": self.is_gpu_enabled(),
                "hd_strategy": self.get_hd_strategy_settings(),
                "mask_refiner_settings": self.get_mask_refiner_settings(),
                "inpainter_runtime": self.get_inpainter_runtime_settings(),
            },
            "paddleocr_vl": self.get_paddleocr_vl_settings(),
            "paddleocr_vl_spotting": (
                self.get_paddleocr_vl_spotting_settings()
            ),
            "hunyuan_ocr": self.get_hunyuan_ocr_settings(),
            "mangalmm_ocr": self.get_mangalmm_ocr_settings(),
            "gemma_local_server": self.get_gemma_local_server_settings(),
            "translation_memory": self.get_translation_memory_settings(),
            "project_checkpoint": (
                self.get_project_checkpoint_settings()
                if checkpoint_checkbox is not None
                else {"enabled": False}
            ),
            "pdf_import": {"format": self.get_pdf_import_format()},
            "llm": self.get_llm_settings(),
            "text_rendering": self.get_text_rendering_settings(),
            "export": self.get_export_settings(),
            "series": self.get_series_settings(),
            "notifications": self.get_notification_settings(),
            "shortcuts": self.ui.shortcuts_page.get_shortcuts(),
            "credentials": self.get_credentials(),
            "save_keys": self.ui.save_keys_checkbox.isChecked(),
        }

    def on_shortcut_changed(self, shortcut_id: str, sequence: str) -> None:
        if self._suppress_live_save:
            return

        settings = QSettings("ComicLabs", "ComicTranslate")
        settings.beginGroup("shortcuts")
        settings.setValue(shortcut_id, sequence)
        settings.endGroup()

        owner = self.window()
        shortcut_ctrl = getattr(owner, "shortcut_ctrl", None)
        if shortcut_ctrl is not None:
            shortcut_ctrl.apply_shortcuts()

    def import_font(self, file_paths: list[str]):
        file_paths = [
            file_path
            for file_path in file_paths
            if file_path.lower().endswith((".ttf", ".ttc", ".otf", ".woff", ".woff2"))
        ]

        user_font_dir = os.path.join(get_user_data_dir(), "fonts")
        if not os.path.exists(user_font_dir):
            os.makedirs(user_font_dir, exist_ok=True)

        if file_paths:
            loaded_families = []
            for src in file_paths:
                dst = os.path.join(user_font_dir, os.path.basename(src))
                if os.path.normcase(src) != os.path.normcase(dst):
                    shutil.copy(src, dst)
                font_family = self.add_font_family(dst)
                if font_family:
                    loaded_families.append(font_family)

            if loaded_families:
                self.font_imported.emit(loaded_families[0])

    def save_settings(self, *, confirm_credential_opt_out: bool = False):
        if self._credential_opt_out_confirmation_active:
            self._save_requested_during_credential_confirmation = True
            return

        settings = QSettings("ComicLabs", "ComicTranslate")
        unconfirmed_credential_opt_out = (
            not self.ui.save_keys_checkbox.isChecked()
            and settings.value("credentials/save_keys", False, type=bool)
            and not confirm_credential_opt_out
        )
        if unconfirmed_credential_opt_out:
            self._set_save_keys_checked(True)
        all_settings = self.get_all_settings()

        def process_group(group_key, group_value, settings_obj: QSettings):
            if is_dataclass(group_value):
                group_value = asdict(group_value)
            if isinstance(group_value, dict):
                settings_obj.beginGroup(group_key)
                for sub_key, sub_value in group_value.items():
                    process_group(sub_key, sub_value, settings_obj)
                settings_obj.endGroup()
            else:
                mapped_value = self.ui.value_mappings.get(group_value, group_value)
                if not should_write_setting_value(group_key, mapped_value):
                    # 확신 없는 값으로 저장된 선택을 덮지 않는다.
                    return
                settings_obj.setValue(group_key, mapped_value)

        for key, value in all_settings.items():
            if key in ("credentials", "save_keys"):
                continue
            process_group(key, value, settings)

        settings.beginGroup("tools")
        settings.endGroup()

        settings.beginGroup("export")
        settings.remove("auto_save")
        settings.remove("archive_save_as")
        settings.remove("automatic_output_format")
        settings.remove("automatic_output_preset")
        settings.remove("automatic_output_png_compression_level")
        settings.remove("automatic_output_jpg_quality")
        settings.remove("automatic_output_webp_quality")
        settings.endGroup()

        settings.beginGroup("series")
        settings.endGroup()

        settings.setValue(
            "updates/developer_mode",
            bool(self.ui.developer_mode_checkbox.isChecked()),
        )

        dictionaries = self.get_dictionary_settings()
        settings.beginGroup("dictionaries")
        settings.setValue(
            "ocr_substitutions_json",
            json.dumps(dictionaries["ocr_substitutions"], ensure_ascii=False),
        )
        settings.setValue(
            "translation_substitutions_json",
            json.dumps(dictionaries["translation_substitutions"], ensure_ascii=False),
        )
        settings.endGroup()

        credentials = self.get_credentials()
        save_keys = self.ui.save_keys_checkbox.isChecked()
        if unconfirmed_credential_opt_out:
            credentials_saved = True
        else:
            settings.beginGroup("credentials")
            credentials_saved = self._save_credentials(
                settings,
                credentials,
                save_keys,
                allow_opt_out=confirm_credential_opt_out,
            )
            settings.endGroup()
        if not credentials_saved:
            self._set_save_keys_checked(True)
            if confirm_credential_opt_out:
                self._show_credential_opt_out_warning()
            else:
                self._show_credential_vault_warning()
        elif self._credential_vault_unavailable:
            self._show_credential_vault_warning()

    def load_settings(self):
        self._loading_settings = True
        self._credential_vault_unavailable.clear()
        self._credential_edited_fields.clear()
        settings = QSettings("ComicLabs", "ComicTranslate")
        pdf_import_format = normalize_pdf_import_format(
            settings.value("pdf_import/format", "png")
        )
        pdf_import_index = self.ui.project_page.pdf_import_format_combo.findData(
            pdf_import_format
        )
        self.ui.project_page.pdf_import_format_combo.setCurrentIndex(
            max(pdf_import_index, 0)
        )
        migrate_retired_gemma_request_mode(settings)
        migrate_retired_gemma_model(settings)
        migrate_managed_runtime_to_llamacpp(settings)
        migrate_project_checkpoint_default(settings)
        migrate_mangalmm_full_page_contract(settings)
        migrate_paddle_crop_direct_transport(settings)
        migrate_gemma_sampler_defaults(settings)

        language = settings.value("language", "English")
        translated_language = self.ui.reverse_mappings.get(language, language)
        lang_index = self.ui.lang_combo.findText(translated_language)
        self.ui.lang_combo.setCurrentIndex(lang_index if lang_index != -1 else 0)

        theme = settings.value("theme", "Dark")
        translated_theme = self.ui.reverse_mappings.get(theme, theme)
        theme_index = self.ui.theme_combo.findText(translated_theme)
        self.ui.theme_combo.setCurrentIndex(theme_index if theme_index != -1 else 0)
        self.theme_changed.emit(translated_theme)

        translator = settings.value("tools/translator", "Custom Local Server(Gemma)", type=str)
        if translator == "Custom":
            translator = self._resolve_legacy_custom_translator()
        elif translator == "Custom Local Server":
            translator = "Custom Local Server(Gemma)"
        elif translator == "Claude-4.5-Sonnet":
            translator = "Claude-4.6-Sonnet"

        settings.beginGroup("tools")
        workflow_mode = settings.value(
            "workflow_mode",
            STAGE_BATCHED_WORKFLOW_MODE,
            type=str,
        )
        self._set_workflow_mode(workflow_mode)
        translated_translator = self.ui.reverse_mappings.get(translator, translator)
        if self.ui.translator_combo.findText(translated_translator) != -1:
            self.ui.translator_combo.setCurrentIndex(self.ui.translator_combo.findText(translated_translator))
        else:
            self.ui.translator_combo.setCurrentIndex(-1)
        self._sync_extra_context_limit(translated_translator)

        ocr = settings.value("ocr", OCR_MODE_PADDLE_VL, type=str)
        self._set_ocr_mode(ocr)

        inpainter = "lama_large_512px"
        translated_inpainter = self.ui.reverse_mappings.get(inpainter, inpainter)
        if self.ui.inpainter_combo.findText(translated_inpainter) != -1:
            self.ui.inpainter_combo.setCurrentIndex(self.ui.inpainter_combo.findText(translated_inpainter))
        else:
            self.ui.inpainter_combo.setCurrentIndex(0)

        detector = "RT-DETR-v2"
        translated_detector = self.ui.reverse_mappings.get(detector, detector)
        if self.ui.detector_combo.findText(translated_detector) != -1:
            self.ui.detector_combo.setCurrentIndex(self.ui.detector_combo.findText(translated_detector))
        else:
            self.ui.detector_combo.setCurrentIndex(0)

        self.ui.tools_page._update_inpainter_runtime_widgets(self.ui.inpainter_combo.currentIndex())

        if is_gpu_available():
            self.ui.use_gpu_checkbox.setChecked(settings.value("use_gpu", True, type=bool))
        else:
            self.ui.use_gpu_checkbox.setChecked(False)

        settings.beginGroup("hd_strategy")
        developer_performance_mode = settings.value(
            "developer_performance_mode",
            False,
            type=bool,
        )
        self.ui.hd_strategy_performance_mode_checkbox.setChecked(
            bool(developer_performance_mode)
        )

        strategy = settings.value("strategy", "Resize", type=str)
        if not self.ui.hd_strategy_performance_mode_checkbox.isChecked():
            strategy = self.ui.tr("Original")
        translated_strategy = self.ui.reverse_mappings.get(strategy, strategy)
        if self.ui.inpaint_strategy_combo.findText(translated_strategy) != -1:
            self.ui.inpaint_strategy_combo.setCurrentIndex(self.ui.inpaint_strategy_combo.findText(translated_strategy))
        else:
            self.ui.inpaint_strategy_combo.setCurrentIndex(0)

        # 저장 쪽이 세 값을 항상 함께 쓰므로 읽기도 대칭으로 셋 다 복원한다. 전략별로만
        # 읽으면 반대편 스핀박스가 생성자 기본값으로 남고, 다음 저장이 그 기본값을
        # 디스크에 확정한다.
        self.ui.resize_spinbox.setValue(settings.value("resize_limit", 960, type=int))
        self.ui.crop_margin_spinbox.setValue(settings.value("crop_margin", 512, type=int))
        self.ui.crop_trigger_spinbox.setValue(settings.value("crop_trigger_size", 512, type=int))
        self.ui.tools_page._set_hd_strategy_performance_mode(
            self.ui.hd_strategy_performance_mode_checkbox.isChecked()
        )
        settings.endGroup()

        runtime_defaults = inpainter_default_settings(inpainter)
        settings.beginGroup("inpainter_runtime")
        self.ui.inpainter_size_combo.setCurrentText(str(settings.value("inpaint_size", runtime_defaults.get("inpaint_size", 2048), type=int)))
        self.ui.inpainter_device_combo.setCurrentText(settings.value("device", runtime_defaults.get("device", "cuda"), type=str))
        self.ui.inpainter_precision_combo.setCurrentText(settings.value("precision", runtime_defaults.get("precision", "fp32"), type=str))
        settings.endGroup()
        settings.endGroup()

        settings.beginGroup("paddleocr_vl")
        self.ui.paddleocr_vl_server_url_input.setText(
            _normalize_managed_endpoint(
                settings.value("server_url", PaddleOCRVLPage.DEFAULT_SERVER_URL, type=str),
                PaddleOCRVLPage.DEFAULT_SERVER_URL,
            )
        )
        self.ui.paddleocr_vl_prettify_checkbox.setChecked(
            settings.value("prettify_markdown", False, type=bool)
        )
        self.ui.paddleocr_vl_visualize_checkbox.setChecked(
            settings.value("visualize", False, type=bool)
        )
        self.ui.paddleocr_vl_max_new_tokens_spinbox.setValue(
            settings.value(
                "max_new_tokens",
                self.ui.paddleocr_vl_page.DEFAULT_MAX_NEW_TOKENS,
                type=int,
            )
        )
        self.ui.paddleocr_vl_parallel_workers_spinbox.setValue(
            settings.value(
                "parallel_workers",
                self.ui.paddleocr_vl_page.DEFAULT_PARALLEL_WORKERS,
                type=int,
            )
        )
        self.ui.paddleocr_vl_persistent_cache_checkbox.setChecked(
            settings.value(
                "persistent_cache_enabled",
                self.ui.paddleocr_vl_page.DEFAULT_PERSISTENT_CACHE_ENABLED,
                type=bool,
            )
        )
        self.ui.paddleocr_vl_persistent_cache_limit_spinbox.setValue(
            settings.value(
                "persistent_cache_limit",
                self.ui.paddleocr_vl_page.DEFAULT_PERSISTENT_CACHE_LIMIT,
                type=int,
            )
        )
        settings.endGroup()

        settings.beginGroup("paddleocr_vl_spotting")
        self.ui.paddleocr_vl_spotting_server_url_input.setText(
            settings.value(
                "server_url",
                PaddleOCRVLSpottingPage.DEFAULT_SERVER_URL,
                type=str,
            )
        )
        self.ui.paddleocr_vl_spotting_max_completion_tokens_spinbox.setValue(
            settings.value(
                "max_completion_tokens",
                PaddleOCRVLSpottingPage.DEFAULT_MAX_COMPLETION_TOKENS,
                type=int,
            )
        )
        self.ui.paddleocr_vl_spotting_request_timeout_spinbox.setValue(
            settings.value(
                "request_timeout_sec",
                PaddleOCRVLSpottingPage.DEFAULT_REQUEST_TIMEOUT_SEC,
                type=int,
            )
        )
        settings.endGroup()

        settings.beginGroup("hunyuan_ocr")
        self.ui.hunyuan_ocr_server_url_input.setText(
            settings.value(
                "server_url",
                HunyuanOCRPage.DEFAULT_SERVER_URL,
                type=str,
            )
        )
        self.ui.hunyuan_ocr_max_completion_tokens_spinbox.setValue(
            settings.value(
                "max_completion_tokens",
                HunyuanOCRPage.DEFAULT_MAX_COMPLETION_TOKENS,
                type=int,
            )
        )
        self.ui.hunyuan_ocr_parallel_workers_spinbox.setValue(
            settings.value(
                "parallel_workers",
                HunyuanOCRPage.DEFAULT_PARALLEL_WORKERS,
                type=int,
            )
        )
        self.ui.hunyuan_ocr_request_timeout_spinbox.setValue(
            settings.value(
                "request_timeout_sec",
                HunyuanOCRPage.DEFAULT_REQUEST_TIMEOUT_SEC,
                type=int,
            )
        )
        self.ui.hunyuan_ocr_raw_response_logging_checkbox.setChecked(
            settings.value("raw_response_logging", False, type=bool)
        )
        settings.endGroup()

        settings.beginGroup("mangalmm_ocr")
        self.ui.mangalmm_ocr_server_url_input.setText(
            settings.value(
                "server_url",
                MangaLMMOCRPage.DEFAULT_SERVER_URL,
                type=str,
            )
        )
        self.ui.mangalmm_ocr_max_completion_tokens_spinbox.setValue(
            settings.value(
                "max_completion_tokens",
                MangaLMMOCRPage.DEFAULT_MAX_COMPLETION_TOKENS,
                type=int,
            )
        )
        self.ui.mangalmm_ocr_parallel_workers_spinbox.setValue(
            settings.value(
                "parallel_workers",
                MangaLMMOCRPage.DEFAULT_PARALLEL_WORKERS,
                type=int,
            )
        )
        self.ui.mangalmm_ocr_request_timeout_spinbox.setValue(
            settings.value(
                "request_timeout_sec",
                MangaLMMOCRPage.DEFAULT_REQUEST_TIMEOUT_SEC,
                type=int,
            )
        )
        self.ui.mangalmm_ocr_raw_response_logging_checkbox.setChecked(
            settings.value("raw_response_logging", False, type=bool)
        )
        self.ui.mangalmm_ocr_safe_resize_checkbox.setChecked(
            settings.value(
                "safe_resize",
                MangaLMMOCRPage.DEFAULT_SAFE_RESIZE,
                type=bool,
            )
        )
        self.ui.mangalmm_ocr_max_pixels_spinbox.setValue(
            settings.value(
                "max_pixels",
                MangaLMMOCRPage.DEFAULT_MAX_PIXELS,
                type=int,
            )
        )
        self.ui.mangalmm_ocr_max_long_side_spinbox.setValue(
            settings.value(
                "max_long_side",
                MangaLMMOCRPage.DEFAULT_MAX_LONG_SIDE,
                type=int,
            )
        )
        settings.endGroup()

        settings.beginGroup("gemma_local_server")
        self.ui.gemma_chunk_size_spinbox.setValue(
            settings.value(
                "chunk_size",
                GemmaLocalServerPage.DEFAULT_CHUNK_SIZE,
                type=int,
            )
        )
        self.ui.gemma_max_completion_tokens_spinbox.setValue(
            settings.value(
                "max_completion_tokens",
                GemmaLocalServerPage.DEFAULT_MAX_COMPLETION_TOKENS,
                type=int,
            )
        )
        self.ui.gemma_request_timeout_spinbox.setValue(
            settings.value(
                "request_timeout_sec",
                GemmaLocalServerPage.DEFAULT_REQUEST_TIMEOUT_SEC,
                type=int,
            )
        )
        self.ui.gemma_temperature_spinbox.setValue(
            settings.value("temperature", GemmaLocalServerPage.DEFAULT_TEMPERATURE, type=float)
        )
        self.ui.gemma_top_k_spinbox.setValue(
            settings.value("top_k", GemmaLocalServerPage.DEFAULT_TOP_K, type=int)
        )
        self.ui.gemma_top_p_spinbox.setValue(
            settings.value("top_p", GemmaLocalServerPage.DEFAULT_TOP_P, type=float)
        )
        self.ui.gemma_min_p_spinbox.setValue(
            settings.value("min_p", GemmaLocalServerPage.DEFAULT_MIN_P, type=float)
        )
        self.ui.gemma_raw_response_logging_checkbox.setChecked(
            settings.value("raw_response_logging", False, type=bool)
        )
        settings.endGroup()

        settings.beginGroup("llm")
        self.ui.extra_context.setPlainText(settings.value("extra_context", ""))
        self.ui.image_checkbox.setChecked(settings.value("image_input_enabled", False, type=bool))
        settings.endGroup()

        settings.beginGroup("text_rendering")
        self.ui.min_font_spinbox.setValue(
            settings.value("min_font_size", self.ui.min_font_spinbox.value(), type=int)
        )
        self.ui.max_font_spinbox.setValue(
            settings.value("max_font_size", self.ui.max_font_spinbox.value(), type=int)
        )
        self.ui.auto_max_font_checkbox.setChecked(
            settings.value("auto_max_font_size", True, type=bool)
        )
        profile_index = self.ui.auto_max_font_profile_combo.findData(
            settings.value("auto_max_font_profile", "current", type=str)
        )
        self.ui.auto_max_font_profile_combo.setCurrentIndex(
            profile_index if profile_index >= 0 else 0
        )
        self.ui.auto_max_font_profile_combo.setEnabled(
            self.ui.auto_max_font_checkbox.isChecked()
        )
        self.ui.uppercase_checkbox.setChecked(
            settings.value("upper_case", False, type=bool)
        )
        settings.endGroup()

        settings.beginGroup("export")
        self.ui.raw_text_checkbox.setChecked(settings.value("export_raw_text", False, type=bool))
        self.ui.translated_text_checkbox.setChecked(
            settings.value("export_translated_text", False, type=bool)
        )
        self.ui.inpainted_image_checkbox.setChecked(
            settings.value("export_inpainted_image", False, type=bool)
        )
        self.ui.ocr_debug_checkbox.setChecked(
            settings.value("export_ocr_debug", False, type=bool)
        )
        self.ui.detector_overlay_checkbox.setChecked(
            settings.value("export_detector_overlay", False, type=bool)
        )
        self.ui.raw_mask_checkbox.setChecked(
            settings.value("export_raw_mask", False, type=bool)
        )
        self.ui.mask_overlay_checkbox.setChecked(
            settings.value("export_mask_overlay", False, type=bool)
        )
        self.ui.cleanup_mask_delta_checkbox.setChecked(
            settings.value("export_cleanup_mask_delta", False, type=bool)
        )
        self.ui.debug_metadata_checkbox.setChecked(
            settings.value("export_debug_metadata", False, type=bool)
        )
        normalized_output_settings = normalize_global_output_settings(
            {
                "automatic_output_target": settings.value(
                    "automatic_output_target",
                    DEFAULT_OUTPUT_TARGET,
                    type=str,
                ),
                "automatic_output_image_format": settings.value(
                    "automatic_output_image_format",
                    settings.value("automatic_output_format", DEFAULT_OUTPUT_IMAGE_FORMAT, type=str),
                    type=str,
                ),
                "automatic_output_archive_format": settings.value(
                    "automatic_output_archive_format",
                    DEFAULT_OUTPUT_ARCHIVE_FORMAT,
                    type=str,
                ),
                "automatic_output_archive_image_format": settings.value(
                    "automatic_output_archive_image_format",
                    DEFAULT_OUTPUT_ARCHIVE_IMAGE_FORMAT,
                    type=str,
                ),
                "automatic_output_archive_compression_level": settings.value(
                    "automatic_output_archive_compression_level",
                    DEFAULT_OUTPUT_ARCHIVE_COMPRESSION_LEVEL,
                    type=int,
                ),
            }
        )
        target_index = self.ui.automatic_output_target_combo.findData(
            normalized_output_settings["automatic_output_target"]
        )
        self.ui.automatic_output_target_combo.setCurrentIndex(max(target_index, 0))
        image_format_index = self.ui.automatic_output_image_format_combo.findData(
            normalized_output_settings["automatic_output_image_format"]
        )
        self.ui.automatic_output_image_format_combo.setCurrentIndex(max(image_format_index, 0))
        archive_format_index = self.ui.automatic_output_archive_format_combo.findData(
            normalized_output_settings["automatic_output_archive_format"]
        )
        self.ui.automatic_output_archive_format_combo.setCurrentIndex(max(archive_format_index, 0))
        archive_image_format_index = self.ui.automatic_output_archive_image_format_combo.findData(
            normalized_output_settings["automatic_output_archive_image_format"]
        )
        self.ui.automatic_output_archive_image_format_combo.setCurrentIndex(
            max(archive_image_format_index, 0)
        )
        self.ui.automatic_output_archive_level_spinbox.setValue(
            int(normalized_output_settings["automatic_output_archive_compression_level"])
        )
        autosave_enabled = settings.value("project_autosave_enabled", False, type=bool)
        owner = self.parent()
        title_bar = getattr(owner, "title_bar", None)
        if title_bar is not None:
            title_bar.set_autosave_checked(bool(autosave_enabled))
        self.ui.project_autosave_interval_spinbox.setValue(
            settings.value("project_autosave_interval_min", 3, type=int)
        )
        self.ui.project_autosave_folder_input.setText(
            settings.value("project_autosave_folder", get_default_project_autosave_dir(), type=str)
        )
        owner = self.window()
        auto_export_source_txt = settings.value("auto_export_source_txt", False, type=bool)
        auto_export_source_md = settings.value("auto_export_source_md", False, type=bool)
        auto_export_translation_txt = settings.value("auto_export_translation_txt", False, type=bool)
        auto_export_translation_md = settings.value("auto_export_translation_md", False, type=bool)
        if getattr(owner, "auto_export_source_txt_checkbox", None) is not None:
            owner.auto_export_source_txt_checkbox.setChecked(bool(auto_export_source_txt))
        if getattr(owner, "auto_export_source_md_checkbox", None) is not None:
            owner.auto_export_source_md_checkbox.setChecked(bool(auto_export_source_md))
        if getattr(owner, "auto_export_translation_txt_checkbox", None) is not None:
            owner.auto_export_translation_txt_checkbox.setChecked(bool(auto_export_translation_txt))
        if getattr(owner, "auto_export_translation_md_checkbox", None) is not None:
            owner.auto_export_translation_md_checkbox.setChecked(bool(auto_export_translation_md))
        settings.endGroup()

        settings.beginGroup("project_checkpoint")
        self.ui.project_checkpoint_enabled_checkbox.setChecked(
            settings.value("enabled", True, type=bool)
        )
        settings.endGroup()

        settings.beginGroup("series")
        self.ui.series_page.set_settings(
            normalize_series_settings(
                {
                    "queue_failure_policy": settings.value("queue_failure_policy", "stop", type=str),
                    "retry_count": settings.value("retry_count", 0, type=int),
                    "retry_delay_sec": settings.value("retry_delay_sec", 0, type=int),
                    "auto_open_failed_child": settings.value("auto_open_failed_child", True, type=bool),
                    "resume_from_first_incomplete": settings.value("resume_from_first_incomplete", True, type=bool),
                    "return_to_series_after_completion": settings.value("return_to_series_after_completion", True, type=bool),
                }
            )
        )
        settings.endGroup()

        settings.beginGroup("dictionaries")
        ocr_rules_json = settings.value("ocr_substitutions_json", "[]", type=str)
        translation_rules_json = settings.value("translation_substitutions_json", "[]", type=str)
        try:
            ocr_rules = json.loads(ocr_rules_json or "[]")
        except Exception:
            ocr_rules = []
        try:
            translation_rules = json.loads(translation_rules_json or "[]")
        except Exception:
            translation_rules = []
        self.ui.user_dictionaries_page.load_rules(ocr_rules, translation_rules)
        settings.endGroup()

        settings.beginGroup("translation_memory")
        self.ui.user_dictionaries_page.load_translation_memory_settings(
            {
                "persistent_cache_enabled": settings.value(
                    "persistent_cache_enabled",
                    True,
                    type=bool,
                ),
                "exact_tm_enabled": settings.value(
                    "exact_tm_enabled",
                    True,
                    type=bool,
                ),
                "result_cache_limit": settings.value(
                    "result_cache_limit",
                    50_000,
                    type=int,
                ),
                "candidate_limit": settings.value(
                    "candidate_limit",
                    5_000,
                    type=int,
                ),
            }
        )
        settings.endGroup()

        settings.beginGroup("notifications")
        self.ui.notifications_page.load_settings(
            enable_completion_sound=settings.value("enable_completion_sound", True, type=bool),
            completion_sound_mode=settings.value("completion_sound_mode", SYSTEM_SOUND_MODE, type=str),
            completion_sound_file=settings.value("completion_sound_file", "", type=str),
            enable_ntfy_notifications=settings.value("enable_ntfy_notifications", False, type=bool),
            ntfy_server_url=settings.value("ntfy_server_url", "", type=str),
            ntfy_topic=settings.value("ntfy_topic", "", type=str),
            ntfy_access_token=settings.value("ntfy_access_token", "", type=str),
            ntfy_send_success=settings.value("ntfy_send_success", True, type=bool),
            ntfy_send_failure=settings.value("ntfy_send_failure", True, type=bool),
            ntfy_send_cancelled=settings.value("ntfy_send_cancelled", True, type=bool),
            ntfy_timeout_sec=settings.value("ntfy_timeout_sec", 10, type=int),
        )
        settings.endGroup()

        settings.beginGroup("shortcuts")
        default_shortcuts = get_default_shortcuts()
        shortcut_values = {}
        for shortcut_id, default_value in default_shortcuts.items():
            shortcut_values[shortcut_id] = settings.value(shortcut_id, default_value, type=str)
        settings.endGroup()
        self.ui.shortcuts_page.load_shortcuts(shortcut_values)
        owner = self.window()
        shortcut_ctrl = getattr(owner, "shortcut_ctrl", None)
        if shortcut_ctrl is not None:
            shortcut_ctrl.apply_shortcuts()

        settings.beginGroup("credentials")
        save_keys = settings.value("save_keys", False, type=bool)
        self.ui.save_keys_checkbox.setChecked(save_keys)
        for service in self.ui.credential_services:
            translated_service = self._normalize_service_name(service)
            for field in self.CREDENTIAL_FIELDS.get(translated_service, ("api_key",)):
                widget = self.ui.credential_widgets.get(f"{translated_service}_{field}")
                if widget is not None:
                    widget.setText(
                        self._load_credential_value(
                            settings,
                            translated_service,
                            field,
                            save_keys,
                        )
                    )
        settings.endGroup()

        self.ui.developer_mode_checkbox.setChecked(
            settings.value("updates/developer_mode", False, type=bool)
        )

        self._current_language = self.ui.lang_combo.currentText()
        self._loading_settings = False
        if self._credential_vault_unavailable:
            self._show_credential_vault_warning()
        owner = self.window()
        if owner is not None and hasattr(owner, "refresh_automatic_output_controls"):
            try:
                owner.refresh_automatic_output_controls()
            except Exception:
                logger.debug("Failed to refresh automatic output controls after loading settings.", exc_info=True)

    def on_language_changed(self, new_language):
        if not self._loading_settings:
            self.show_restart_dialog(new_language)

    def play_test_completion_sound(self) -> None:
        settings = self.get_notification_settings()
        play_completion_sound(
            str(settings.get("completion_sound_mode") or SYSTEM_SOUND_MODE),
            str(settings.get("completion_sound_file") or ""),
        )

    def play_test_ntfy_notification(self) -> None:
        settings = self.get_notification_settings()
        if not str(settings.get("ntfy_topic") or "").strip():
            Messages.show_warning(
                self,
                self.tr("Enter an ntfy topic before sending a test notification."),
                duration=5,
                closable=True,
                source="settings",
            )
            return

        sent = send_test_ntfy_notification(settings)
        if sent:
            Messages.show_success(
                self,
                self.tr("Test ntfy notification sent."),
                duration=5,
                closable=True,
                source="settings",
            )
            return

        Messages.show_warning(
            self,
            self.tr("Unable to send the ntfy test notification right now. Check the settings and try again."),
            duration=5,
            closable=True,
            source="settings",
        )

    def _show_message_box(self, icon: QtWidgets.QMessageBox.Icon, title: str, text: str):
        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(icon)
        msg_box.setWindowTitle(title)
        msg_box.setText(text)
        ok_btn = msg_box.addButton(self.tr("OK"), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        msg_box.setDefaultButton(ok_btn)
        msg_box.exec()

    def _ask_yes_no(self, title: str, text: str, default_yes: bool = False) -> bool:
        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        msg_box.setWindowTitle(title)
        msg_box.setText(text)
        yes_btn = msg_box.addButton(self.tr("Yes"), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        no_btn = msg_box.addButton(self.tr("No"), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        msg_box.setDefaultButton(yes_btn if default_yes else no_btn)
        msg_box.exec()
        return msg_box.clickedButton() == yes_btn

    def show_restart_dialog(self, new_language):
        from modules.utils.common_utils import restart_application

        response = self._ask_yes_no(
            self.tr("Restart Required"),
            self.tr("The application needs to restart for the language changes to take effect.\nRestart now?"),
            default_yes=True,
        )

        if response:
            self.save_settings()
            self._current_language = new_language
            restart_application()
        else:
            self._loading_settings = True
            self.ui.lang_combo.setCurrentText(self._current_language)
            self._loading_settings = False

    def get_min_font_size(self):
        return int(self.ui.min_font_spinbox.value())

    def get_max_font_size(self):
        return int(self.ui.max_font_spinbox.value())

    def add_font_family(self, font_input: str) -> QFont:
        if os.path.splitext(font_input)[1].lower() in [".ttf", ".ttc", ".otf", ".woff", ".woff2"]:
            font_id = QFontDatabase.addApplicationFont(font_input)
            if font_id != -1:
                font_families = QFontDatabase.applicationFontFamilies(font_id)
                if font_families:
                    return font_families[0]

        return font_input

    def check_for_updates(self, is_background=False):
        self._is_background_check = is_background
        if not is_background:
            self.ui.check_update_button.setEnabled(False)
            self.ui.check_update_button.setText(self.tr("Checking..."))
        self.update_checker.check_for_updates()

    def on_update_available(self, version, release_url, download_url):
        if not self._is_background_check:
            self.ui.check_update_button.setEnabled(True)
            self.ui.check_update_button.setText(self.tr("Check for Updates"))

        settings = QSettings("ComicLabs", "ComicTranslate")
        ignored_version = settings.value("updates/ignored_version", "")

        if self._is_background_check and version == ignored_version:
            return

        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setWindowTitle(self.tr("Update Available"))
        msg_box.setTextFormat(Qt.RichText)
        msg_box.setTextInteractionFlags(Qt.TextBrowserInteraction)
        msg_box.setText(self.tr("A new version {version} is available.").format(version=version))
        link_text = self.tr("Release Notes")
        msg_box.setInformativeText(f'<a href="{release_url}" style="color: #4da6ff;">{link_text}</a>')

        download_btn = msg_box.addButton(self.tr("Yes"), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        msg_box.addButton(self.tr("No"), QtWidgets.QMessageBox.ButtonRole.RejectRole)

        dotted_ask_btn = None
        if self._is_background_check:
            dotted_ask_btn = msg_box.addButton(
                self.tr("Skip This Version"),
                QtWidgets.QMessageBox.ButtonRole.ApplyRole,
            )

        msg_box.setDefaultButton(download_btn)
        msg_box.exec()

        if msg_box.clickedButton() == download_btn:
            self.start_download(download_url)
        elif dotted_ask_btn and msg_box.clickedButton() == dotted_ask_btn:
            settings.setValue("updates/ignored_version", version)

    def on_up_to_date(self):
        if self._is_background_check:
            return

        self.ui.check_update_button.setEnabled(True)
        self.ui.check_update_button.setText(self.tr("Check for Updates"))
        self._show_message_box(
            QtWidgets.QMessageBox.Icon.Information,
            self.tr("Up to Date"),
            self.tr("You are using the latest version."),
        )

    def on_update_error(self, message):
        if self._is_background_check:
            logger.error(f"Background update check failed: {message}")
            return

        self.ui.check_update_button.setEnabled(True)
        self.ui.check_update_button.setText(self.tr("Check for Updates"))
        if self.update_dialog:
            self.update_dialog.close()

        self._show_message_box(
            QtWidgets.QMessageBox.Icon.Warning,
            self.tr("Update Error"),
            message,
        )

    def start_download(self, url):
        self.update_dialog = QtWidgets.QProgressDialog(
            self.tr("Downloading update..."),
            self.tr("Cancel"),
            0,
            100,
            self,
        )
        self.update_dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self.update_dialog.show()

        filename = url.split("/")[-1]
        self.update_checker.download_installer(url, filename)

    def on_download_progress(self, percent):
        if self.update_dialog:
            self.update_dialog.setValue(percent)

    def on_download_finished(self, file_path):
        if self.update_dialog:
            self.update_dialog.close()

        if self._ask_yes_no(
            self.tr("Download Complete"),
            self.tr("Release package downloaded to {path}. Open it now?").format(path=file_path),
            default_yes=True,
        ):
            self.update_checker.run_installer(file_path)

    def shutdown(self):
        if getattr(self, "_is_shutting_down", False):
            return
        self._is_shutting_down = True

        try:
            self.update_checker.shutdown()
        except Exception:
            pass

        if self.update_dialog:
            try:
                self.update_dialog.close()
            except Exception:
                pass
