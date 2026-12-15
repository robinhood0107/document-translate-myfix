import logging
import os
import requests
import numpy as np
import shutil
import tempfile
import traceback
from typing import Any, Callable, Tuple
from PIL import Image as PILImage

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QCoreApplication, QThreadPool
from PySide6.QtGui import QUndoGroup, QUndoStack, QIcon

from app.ui.main_window import ComicTranslateUI
from app.ui.messages import Messages
from app.projects.project_types import (
    PROJECT_KIND_SERIES,
    PROJECT_KIND_SINGLE,
    has_project_file_extension,
    is_series_project_file,
)

from modules.ocr.local_runtime import LocalOCRRuntimeManager
from modules.translation.local_runtime import LocalGemmaRuntimeManager
from modules.utils.local_llama_router import LocalLlamaRouterCoordinator
from modules.ocr.selection import (
    OCR_MODE_BEST_LOCAL,
    STAGE_BATCHED_WORKFLOW_MODE,
    normalize_ocr_mode,
    resolve_ocr_engine,
)
from app.ui.canvas.text_item import TextBlockItem
from app.ui.commands.box import DeleteBoxesCommand, DeleteTextBoxCommand
from app.path_materialization import ensure_path_materialized

from modules.utils.textblock import TextBlock
from modules.utils.file_handler import FileHandler
from modules.utils.pdf_pages import PdfImportError
from modules.utils.image_safety import ImageResourceLimitError, MAX_IMAGE_PIXELS
from modules.utils.automatic_progress import AutomaticProgressTracker
from modules.utils.download import set_download_callback
from modules.utils.notification_sound import SYSTEM_SOUND_MODE, notify_pipeline_event, play_completion_sound
from modules.utils.archives import make as make_archive
from modules.utils.automatic_output import (
    OUTPUT_TARGET_ARCHIVE,
    OUTPUT_TARGET_IMAGES,
    build_archive_page_file_name,
    build_series_output_dir,
    default_project_output_preferences,
    estimate_archive_options_for_pages,
    format_estimate_size_text,
    format_estimate_ratio_text,
    format_estimate_seconds_text,
    is_individual_images_mode,
    is_single_archive_mode,
    normalize_project_output_preferences,
    preserve_preview_file,
    reserve_unique_dir,
    reserve_unique_path,
    resolve_automatic_output_settings,
    resolve_forced_archive_output_path,
    resolve_series_folder_name,
    write_archive_image,
)
from modules.utils.txt_md_exchange import (
    apply_translation_pages,
    collect_page_entries,
    dump_exchange_text,
    find_duplicate_page_names,
    page_name_from_path,
    parse_translation_exchange_file,
)
from pipeline.main_pipeline import ComicTranslatePipeline

from app.controllers.image import ImageStateController
from app.controllers.rect_item import RectItemController
from app.controllers.projects import ProjectController
from app.controllers.text import TextController
from app.controllers.webtoons import WebtoonController
from app.controllers.search_replace import SearchReplaceController
from app.controllers.shortcuts import ShortcutController
from app.controllers.task_runner import TaskRunnerController
from app.controllers.batch_report import BatchReportController
from app.controllers.manual_workflow import ManualWorkflowController
from app.controllers.open_workspace import OpenWorkspaceCoordinator
from app.controllers.series import SeriesController
from modules.utils.exceptions import (
    LocalServiceError,
    LocalServiceConnectionError,
    LocalServiceSetupError,
    OperationCancelledError,
)
from modules.utils.debug_artifacts import (
    finish_debug_artifact_run,
    prepare_debug_artifact_run,
)


logger = logging.getLogger(__name__)


def _env_enabled(name: str) -> bool:
    value = str(os.environ.get(name, "") or "").strip().lower()
    return value in {"1", "true", "yes", "on"}


# Toggle memory logging / benchmark diagnostics from the environment.
ENABLE_MEMLOGGER = _env_enabled("CT_ENABLE_MEMLOG") or _env_enabled("CT_ENABLE_GPU_BENCH")
DISABLE_BACKGROUND_UPDATE_CHECK = _env_enabled("CT_DISABLE_UPDATE_CHECK")


def _runtime_service_event_key(service_name: str) -> str:
    normalized = str(service_name or "").strip().lower()
    if "paddle" in normalized and "spotting" in normalized:
        return "paddleocr_vl_spotting"
    if "gemma" in normalized:
        return "gemma"
    if "paddle" in normalized:
        return "paddleocr_vl"
    if "hunyuan" in normalized:
        return "hunyuanocr"
    if "manga" in normalized:
        return "mangalmm"
    return "batch"


class ComicTranslate(ComicTranslateUI):
    image_processed = QtCore.Signal(int, object, str)
    patches_processed = QtCore.Signal(list, str)
    progress_update = QtCore.Signal(int, int, int, int, bool)
    runtime_progress_update = QtCore.Signal(dict, object)
    image_skipped = QtCore.Signal(str, str, str)
    blk_rendered = QtCore.Signal(str, int, object, str)
    render_state_ready = QtCore.Signal(str)
    download_event = QtCore.Signal(str, str)  # status, name

    def __init__(self, parent=None):
        super(ComicTranslate, self).__init__(parent)
        self.setWindowTitle("Project1.ctpr[*]")

        # Memory logging toggle for local diagnostics.
        # Start as early as possible after QWidget init so we can attribute idle RSS.
        self._memlogger = None
        if ENABLE_MEMLOGGER:
            try:
                from modules.utils.memlog import MemLogger

                self._memlogger = MemLogger(self)
                self._memlogger.start()
                self._memlogger.emit("after_super_init")
            except Exception:
                self._memlogger = None

        # Explicitly set window icon to ensure it persists after splash screen
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        icon_path = os.path.join(current_file_dir, 'resources', 'icons', 'icon.ico')
        self.setWindowIcon(QIcon(icon_path))

        self.blk_list: list[TextBlock] = []   
        self.curr_tblock: TextBlock = None
        self.curr_tblock_item: TextBlockItem = None     

        self.image_files = []
        self.selected_batch = []
        self.curr_img_idx = -1
        self.image_states = {}
        self.image_data = {}  # Store the latest version of each image
        self.image_history = {}  # Store file path history for all images
        self.in_memory_history = {}  # Store image history for recent images
        self.current_history_index = {}  # Current position in the history for each image
        self.displayed_images = set()  # Set to track displayed images
        self.image_patches = {}  # Store patches for each image
        self.in_memory_patches = {}  # Store patches in memory for each image
        self.image_cards = []
        self.current_card = None
        self.max_images_in_memory = 5
        self.loaded_images = []

        self.undo_group = QUndoGroup(self)
        self.undo_stacks: dict[str, QUndoStack] = {}
        self.undo_group.activeStackChanged.connect(self.update_undo_redo_actions)
        self.project_file = None
        self.project_kind = PROJECT_KIND_SINGLE
        self.temp_dir = tempfile.mkdtemp()
        self._manual_dirty = False
        self._dirty_revision = 0
        self._skip_close_prompt = False
        self.project_output_preferences = default_project_output_preferences()
        self._automatic_output_controls_updating = False
        self._automatic_output_page_metrics_cache: dict[str, dict[str, object]] = {}
        self._render_dirty_ui_refresh_pending = False

        self.pipeline = ComicTranslatePipeline(self)
        try:
            if self._memlogger is not None:
                self._memlogger.emit("after_pipeline_init")
        except Exception:
            pass
        self.file_handler = FileHandler()
        self.threadpool = QThreadPool()
        self.current_worker = None
        self._batch_active = False
        self._batch_cancel_requested = False
        self._batch_pause_requested = False
        self._batch_archive_finalizing = False
        self._batch_failed = False
        self._active_batch_callback_token = None
        self._active_batch_operation_callback = None
        self._active_stage_run_processor = None
        self._active_stage_run_token = None
        self._active_stage_export_settings = None
        self._current_batch_run_type = None
        self._last_batch_request_paths = []
        self._last_batch_run_type = "batch"
        self._last_batch_failure_detail = ""
        self._automatic_progress_settings_target = None
        self._last_runtime_preview_path = ""
        self._last_batch_output_root = ""
        self._intermediate_preview_disabled_notices = set()
        self._automatic_progress_tracker = AutomaticProgressTracker()
        self.local_llama_router_coordinator = LocalLlamaRouterCoordinator()
        self.local_ocr_runtime_manager = LocalOCRRuntimeManager(
            router_coordinator=self.local_llama_router_coordinator,
        )
        self.local_translation_runtime_manager = LocalGemmaRuntimeManager(
            router_coordinator=self.local_llama_router_coordinator,
        )
        self.local_ocr_runtime_manager.set_router_gemma_manager(
            self.local_translation_runtime_manager,
        )

        self.image_ctrl = ImageStateController(self)
        self.rect_item_ctrl = RectItemController(self)
        self.project_ctrl = ProjectController(self)
        self.series_ctrl = SeriesController(self)
        self.text_ctrl = TextController(self)
        self.webtoon_ctrl = WebtoonController(self)
        self.search_ctrl = SearchReplaceController(self)
        self.shortcut_ctrl = ShortcutController(self)
        self.task_runner_ctrl = TaskRunnerController(self)
        self.open_workspace_ctrl = OpenWorkspaceCoordinator(self)
        self.batch_report_ctrl = BatchReportController(self)
        self.manual_workflow_ctrl = ManualWorkflowController(self)
        try:
            if self._memlogger is not None:
                self._memlogger.emit("after_controllers_init")
        except Exception:
            pass

        self.image_skipped.connect(self.image_ctrl.on_image_skipped)
        self.image_processed.connect(self.image_ctrl.on_image_processed)
        self.patches_processed.connect(self.image_ctrl.on_inpaint_patches_processed)
        self.progress_update.connect(self.update_progress)
        self.blk_rendered.connect(self.text_ctrl.on_blk_rendered)
        self.render_state_ready.connect(self.image_ctrl.on_render_state_ready)
        self.render_state_ready.connect(self.project_ctrl._on_batch_page_done)
        self.download_event.connect(self.on_download_event)
        self.runtime_progress_update.connect(self._on_queued_runtime_progress)

        self.connect_ui_elements()
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)

        # 시작 시퀀스 전체를 로딩 구간으로 감싼다. `load_main_page_settings` 가 설정
        # 페이지 위젯을 건드리는데, 감싸지 않으면 그것이 자동저장을 깨워 아직 채워지지
        # 않은 위젯의 생성자 기본값을 디스크에 확정한다.
        self.project_ctrl.connect_main_page_persistence()
        self.settings_page.begin_external_load()
        try:
            self.project_ctrl.load_main_page_settings()
            self.settings_page.load_settings()
        finally:
            self.settings_page.end_external_load()
            # 로드 중 걸린 저장 예약은 사용자 변경이 아니므로 버린다.
            self.project_ctrl.cancel_scheduled_main_page_settings_save()
        self.refresh_inpaint_tool_ui()
        self.refresh_box_delete_ui()
        self.project_ctrl.initialize_autosave()

        # Populate the home screen with any previously-saved recent projects
        self.startup_home.populate(self.project_ctrl.get_recent_projects())
        self._set_project_navigation_enabled(True)
        
        # Check for updates in background
        if not DISABLE_BACKGROUND_UPDATE_CHECK:
            self.settings_page.check_for_updates(is_background=True)

        self._processing_page_change = False  # Flag to prevent recursive page change handling

        # Hook the global download callback so utils can notify us
        def _dl_cb(status: str, name: str):
            # Ensure cross-thread safe emit
            try:
                self.download_event.emit(status, name)
            except Exception:
                pass
        set_download_callback(_dl_cb)

    def emit_memlog(self, tag: str, **extra):
        try:
            if self._memlogger is not None:
                self._memlogger.emit(tag, extra=extra or None)
        except Exception:
            pass

    def connect_ui_elements(self):
        # Browsers
        self.image_browser_button.sig_files_changed.connect(self._guarded_thread_load_images)
        self.document_browser_button.sig_files_changed.connect(self._guarded_thread_load_images)
        self.archive_browser_button.sig_files_changed.connect(self._guarded_thread_load_images)
        self.comic_browser_button.sig_files_changed.connect(self._guarded_thread_load_images)
        self.psd_browser_button.sig_files_changed.connect(self._guarded_thread_load_images)
        self.project_browser_button.sig_file_changed.connect(self._guarded_thread_load_project)
        self.insert_browser_button.sig_files_changed.connect(self.image_ctrl.thread_insert)

        self.save_browser.sig_file_changed.connect(self.image_ctrl.save_current_image)
        self.save_all_browser.sig_file_changed.connect(self.project_ctrl.save_and_make)
        self.save_project_button.clicked.connect(self.project_ctrl.thread_save_project)
        self.save_as_project_button.clicked.connect(self.project_ctrl.thread_save_as_project)
        self.settings_page.ui.project_page.open_checkpoint_folder_requested.connect(
            self.project_ctrl.open_project_checkpoint_folder
        )
        self.settings_page.ui.project_page.clean_checkpoint_cache_requested.connect(
            self.project_ctrl.clean_project_checkpoint_cache
        )
        self.settings_page.ui.project_page.force_checkpoint_recompute_requested.connect(
            self.project_ctrl.force_recompute_project_checkpoints
        )
        self.drag_browser.sig_files_changed.connect(self._guarded_thread_load_images)
       
        self.manual_radio.clicked.connect(self.manual_mode_selected)
        self.automatic_radio.clicked.connect(self.batch_mode_selected)
        sync_project_tool_status = getattr(
            self.settings_page,
            "_sync_project_tool_selection_status",
            None,
        )
        if callable(sync_project_tool_status):
            self.manual_radio.toggled.connect(sync_project_tool_status)
            self.automatic_radio.toggled.connect(sync_project_tool_status)
            sync_project_tool_status()
        
        # Webtoon mode toggle
        self.webtoon_toggle.clicked.connect(self.webtoon_ctrl.toggle_webtoon_mode)
        self.webtoon_toggle.toggled.connect(
            self.settings_page._schedule_project_tool_selection_status
        )

        # Connect buttons from button_groups
        self.hbutton_group.get_button_group().buttons()[0].clicked.connect(lambda: self.block_detect())
        self.hbutton_group.get_button_group().buttons()[1].clicked.connect(self.ocr)
        self.hbutton_group.get_button_group().buttons()[2].clicked.connect(self.translate_image)
        self.hbutton_group.get_button_group().buttons()[3].clicked.connect(self.load_segmentation_points)
        self.hbutton_group.get_button_group().buttons()[4].clicked.connect(self.inpaint_and_set)
        self.hbutton_group.get_button_group().buttons()[5].clicked.connect(self.text_ctrl.render_text)

        undo_buttons = self.undo_tool_group.get_button_group().buttons()
        undo_buttons[0].clicked.connect(self._perform_toolbar_undo)
        undo_buttons[1].clicked.connect(self._perform_toolbar_redo)
        self.update_undo_redo_actions()

        # Connect other buttons and widgets
        self.translate_button.clicked.connect(self.start_batch_process)
        self.cancel_button.clicked.connect(self.cancel_current_task)
        self.batch_report_button.clicked.connect(self.show_latest_batch_report)
        self.retry_failed_button.clicked.connect(self.retry_failed_batch_pages)
        self.one_page_auto_button.clicked.connect(self.start_one_page_auto_process)
        self.pipeline_status_panel.cancel_requested.connect(self._on_automatic_progress_cancel)
        self.pipeline_status_panel.pause_requested.connect(self.series_ctrl.pause_queue_translation)
        self.pipeline_status_panel.retry_requested.connect(self._on_automatic_progress_retry)
        self.pipeline_status_panel.open_settings_requested.connect(self._on_automatic_progress_open_settings)
        self.pipeline_status_panel.report_requested.connect(self.show_latest_batch_report)
        self.pipeline_status_panel.open_output_requested.connect(self._open_latest_batch_output)
        self.pipeline_status_panel.open_series_board_requested.connect(self.series_ctrl.show_board_during_queue)
        self.pipeline_status_panel.open_current_series_item_requested.connect(self.series_ctrl.open_active_queue_item)
        self.set_all_button.clicked.connect(self.text_ctrl.set_src_trg_all)
        self.clear_rectangles_button.clicked.connect(self.image_viewer.clear_rectangles)
        self.clear_brush_strokes_button.clicked.connect(self.image_viewer.clear_brush_strokes)
        self.export_source_txt_button.clicked.connect(lambda: self.export_source_exchange(".txt"))
        self.import_translation_txt_button.clicked.connect(lambda: self.import_translation_exchange(".txt"))
        self.export_source_md_button.clicked.connect(lambda: self.export_source_exchange(".md"))
        self.import_translation_md_button.clicked.connect(lambda: self.import_translation_exchange(".md"))
        self.draw_blklist_blks.clicked.connect(self.restore_text_blocks)
        self.change_all_blocks_size_dec.clicked.connect(lambda: self.text_ctrl.change_all_blocks_size(-int(self.change_all_blocks_size_diff.text())))
        self.change_all_blocks_size_inc.clicked.connect(lambda: self.text_ctrl.change_all_blocks_size(int(self.change_all_blocks_size_diff.text())))
        self.delete_button.clicked.connect(self.delete_selected_box)
        if hasattr(self, "delete_block_button"):
            self.delete_block_button.clicked.connect(self.delete_selected_box)
        for checkbox in (
            self.auto_export_source_txt_checkbox,
            self.auto_export_source_md_checkbox,
            self.auto_export_translation_txt_checkbox,
            self.auto_export_translation_md_checkbox,
        ):
            checkbox.stateChanged.connect(self.settings_page._save_settings_if_not_loading)
        self.output_use_global_checkbox.stateChanged.connect(self._on_project_output_use_global_changed)
        self.output_target_combo.currentIndexChanged.connect(self._on_project_output_selection_changed)
        self.output_image_format_combo.currentIndexChanged.connect(self._on_project_output_selection_changed)
        self.output_archive_format_combo.currentIndexChanged.connect(self._on_project_output_selection_changed)
        self.output_archive_image_format_combo.currentIndexChanged.connect(self._on_project_output_selection_changed)
        self.output_archive_level_spinbox.valueChanged.connect(self._on_project_output_selection_changed)
        for signal in (
            self.settings_page.ui.automatic_output_target_combo.currentIndexChanged,
            self.settings_page.ui.automatic_output_image_format_combo.currentIndexChanged,
            self.settings_page.ui.automatic_output_archive_format_combo.currentIndexChanged,
            self.settings_page.ui.automatic_output_archive_image_format_combo.currentIndexChanged,
            self.settings_page.ui.automatic_output_archive_level_spinbox.valueChanged,
        ):
            signal.connect(self._on_global_output_settings_changed)
        self.rerender_current_button.clicked.connect(
            lambda: self.project_ctrl.rerender_output_scope("current")
        )
        self.rerender_dirty_button.clicked.connect(
            lambda: self.project_ctrl.rerender_output_scope("dirty")
        )
        self.rerender_all_button.clicked.connect(
            lambda: self.project_ctrl.rerender_output_scope("all")
        )
        self.open_output_folder_button.clicked.connect(self.project_ctrl.open_output_folder)

        # Connect text edit widgets
        self.s_text_edit.textChanged.connect(self.text_ctrl.update_text_block)
        self.t_text_edit.textChanged.connect(self.text_ctrl.update_text_block_from_edit)

        self.s_combo.currentTextChanged.connect(self.text_ctrl.save_src_trg)
        self.t_combo.currentTextChanged.connect(self.text_ctrl.save_src_trg)

        # Connect image viewer signals for both modes
        self.image_viewer.rectangle_selected.connect(self.rect_item_ctrl.handle_rectangle_selection)
        self.image_viewer.rectangle_created.connect(self.rect_item_ctrl.handle_rectangle_creation)
        self.image_viewer.text_box_created.connect(self.text_ctrl.handle_text_box_creation)
        self.image_viewer.rectangle_deleted.connect(self.rect_item_ctrl.handle_rectangle_deletion)
        self.image_viewer.command_emitted.connect(self.push_command)
        self.image_viewer.restore_stroke_requested.connect(self.image_ctrl.apply_restore_stroke)
        self.image_viewer.connect_rect_item.connect(self.rect_item_ctrl.connect_rect_item_signals)
        self.image_viewer.connect_text_item.connect(self.text_ctrl.connect_text_item_signals)
        self.image_viewer.page_changed.connect(self.webtoon_ctrl.on_page_changed)
        self.image_viewer.page_changed.connect(lambda _page_index: self.refresh_inpaint_tool_ui())
        self.image_viewer.clear_text_edits.connect(self.text_ctrl.clear_text_edits)

        try:
            if self._memlogger is not None:
                self._memlogger.emit("after_signal_wiring")
        except Exception:
            pass

        # Rendering
        self.font_dropdown.currentTextChanged.connect(self.text_ctrl.on_font_dropdown_change)
        self.font_size_dropdown.currentTextChanged.connect(self.text_ctrl.on_font_size_change)
        self.line_spacing_dropdown.currentTextChanged.connect(self.text_ctrl.on_line_spacing_change)
        self.block_font_color_button.clicked.connect(self.text_ctrl.on_font_color_change)
        self.alignment_tool_group.get_button_group().buttons()[0].clicked.connect(self.text_ctrl.left_align)
        self.alignment_tool_group.get_button_group().buttons()[1].clicked.connect(self.text_ctrl.center_align)
        self.alignment_tool_group.get_button_group().buttons()[2].clicked.connect(self.text_ctrl.right_align)
        self.vertical_alignment_tool_group.sig_checked_changed.connect(self.text_ctrl.on_vertical_alignment_changed)
        self.bold_button.clicked.connect(self.text_ctrl.bold)
        self.italic_button.clicked.connect(self.text_ctrl.italic)
        self.underline_button.clicked.connect(self.text_ctrl.underline)
        self.outline_font_color_button.clicked.connect(self.text_ctrl.on_outline_color_change)
        self.outline_width_dropdown.currentTextChanged.connect(self.text_ctrl.on_outline_width_change)
        self.outline_checkbox.stateChanged.connect(self.text_ctrl.toggle_outline_settings)
        self.outline_checkbox.stateChanged.connect(self.text_ctrl.sync_outline_mode_group)
        self.outline_mode_group.sig_checked_changed.connect(self.text_ctrl.on_outline_mode_group_changed)
        self.text_ctrl.sync_outline_mode_group(2 if self.outline_checkbox.isChecked() else 0)

        # Page List
        self.page_list.currentItemChanged.connect(self.image_ctrl.on_card_selected)
        self.page_list.selection_changed.connect(self.image_ctrl.on_selection_changed)
        self.page_list.order_changed.connect(self.image_ctrl.handle_image_reorder)
        self.page_list.del_img.connect(self.image_ctrl.handle_image_deletion)
        self.page_list.insert_browser.sig_files_changed.connect(self.image_ctrl.thread_insert)
        self.page_list.toggle_skip_img.connect(self.image_ctrl.handle_toggle_skip_images)
        self.page_list.translate_imgs.connect(self.batch_translate_selected)
        self.page_list.sort_requested.connect(self.image_ctrl.sort_images)

        # New project and safety confirmations
        self.new_project_button.clicked.connect(self._on_new_project_clicked)
        self.recent_project_button.clicked.connect(self._open_latest_recent_project)

        # Home screen signals
        self.startup_home.sig_open_files.connect(self._guarded_thread_load_images)
        self.startup_home.sig_open_project.connect(self._open_project_from_home)
        self.startup_home.sig_create_series.connect(self.series_ctrl.prompt_new_series_project)
        self.startup_home._sig_remove_one.connect(self._on_home_remove_recent)
        self.startup_home._sig_clear_all.connect(self._on_home_clear_recent)
        self.startup_home._sig_pin.connect(
            lambda path, pinned: self.project_ctrl.toggle_pin_project(path, pinned)
        )
        self.title_bar.project_target_requested.connect(self._on_project_target_requested)
        self.series_workspace.open_item_requested.connect(self.series_ctrl.request_open_item)
        self.series_workspace.remove_item_requested.connect(self.series_ctrl.request_remove_item)
        self.series_workspace.reorder_requested.connect(self.series_ctrl.request_reorder)
        self.series_workspace.queue_index_requested.connect(self.series_ctrl.request_queue_index_change)
        self.series_workspace.status_change_requested.connect(self.series_ctrl.request_item_status_change)
        self.series_workspace.add_files_requested.connect(self.series_ctrl.request_add_files)
        self.series_workspace.add_folder_requested.connect(self.series_ctrl.request_add_folder)
        self.series_workspace.back_requested.connect(self.series_ctrl.request_back)
        self.series_workspace.forward_requested.connect(self.series_ctrl.request_forward)
        self.series_workspace.tree_jump_requested.connect(self.series_ctrl.request_tree_jump)
        self.series_workspace.auto_translate_requested.connect(self.series_ctrl.start_queue_translation)
        self.series_workspace.pause_requested.connect(self.series_ctrl.pause_queue_translation)
        self.series_workspace.resume_requested.connect(self.series_ctrl.resume_queue_translation)
        self.series_workspace.open_failed_item_requested.connect(self.series_ctrl.open_last_failed_item)
        self.series_workspace.open_current_item_requested.connect(self.series_ctrl.open_active_queue_item)
        self.series_workspace.open_series_settings_requested.connect(self.series_ctrl.edit_series_settings_dialog)
        self.series_workspace.global_settings_changed.connect(self.series_ctrl.request_global_settings_change)

        # 자식 프로젝트 화면의 컨텍스트 표시줄. 보드 링크는 큐 실행 중에도
        # 살아 있어야 하므로 `show_board_during_queue` 로 보낸다.
        self.series_breadcrumb.board_requested.connect(self.series_ctrl.show_board_during_queue)
        self.series_breadcrumb.back_requested.connect(self.series_ctrl.request_back)

    def _set_project_navigation_enabled(self, enabled: bool) -> None:
        widgets = [
            getattr(self, "new_project_button", None),
            getattr(self, "tool_browser", None),
            getattr(self, "recent_project_button", None),
            getattr(self, "drag_browser", None),
            getattr(self.title_bar, "project_button", None) if hasattr(self, "title_bar") else None,
        ]
        for widget in widgets:
            if widget is None:
                continue
            widget.setEnabled(bool(enabled))
        if not enabled and hasattr(self, "title_bar"):
            tool_menu = getattr(self, "tool_menu", None)
            if tool_menu is not None:
                tool_menu.hide()
            popup = getattr(self.title_bar, "_project_popup", None)
            if popup is not None:
                popup.hide()
        if hasattr(self, "startup_home") and self.startup_home is not None:
            self.startup_home.set_actions_enabled(bool(enabled))

    def clear_automatic_output_metric_cache(self) -> None:
        self._automatic_output_page_metrics_cache.clear()

    def _set_combo_to_data(self, combo: QtWidgets.QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index < 0 and combo.count() > 0:
            index = 0
        combo.setCurrentIndex(index)

    def get_project_output_preferences(self) -> dict[str, str]:
        return normalize_project_output_preferences(self.project_output_preferences)

    def set_project_output_preferences(
        self,
        preferences: dict[str, object] | None,
        *,
        mark_dirty: bool = False,
    ) -> None:
        normalized = normalize_project_output_preferences(preferences)
        changed = normalized != self.get_project_output_preferences()
        self.project_output_preferences = normalized
        self.refresh_automatic_output_controls()
        if changed and mark_dirty and self.image_files:
            self.mark_all_render_dirty()
            self.mark_project_dirty()

    def get_resolved_export_settings(self) -> dict[str, object]:
        export_settings = dict(self.settings_page.get_export_settings())
        export_settings.update(
            self.settings_page.get_resolved_automatic_output_settings(
                self.get_project_output_preferences()
            )
        )
        return export_settings

    def _on_global_output_settings_changed(self, *_args) -> None:
        self.refresh_automatic_output_controls()
        try:
            if self.image_files and self.get_project_output_preferences().get("output_use_global", True):
                self.mark_all_render_dirty()
        except Exception:
            logger.debug("Failed to mark outputs dirty after global output setting change.", exc_info=True)

    def _current_image_path(self) -> str | None:
        if 0 <= self.curr_img_idx < len(self.image_files):
            return self.image_files[self.curr_img_idx]
        return None

    def create_undo_stack_for_path(self, file_path: str) -> QUndoStack:
        stack = QUndoStack(self)
        self.register_undo_stack_for_path(file_path, stack)
        return stack

    def _disconnect_undo_stack_signals(self, stack: QUndoStack) -> None:
        for signal_name in ("cleanChanged", "indexChanged", "canUndoChanged", "canRedoChanged"):
            try:
                getattr(stack, signal_name).disconnect()
            except (RuntimeError, TypeError):
                pass

    def _detach_undo_stack(self, stack: QUndoStack | None) -> None:
        if stack is None:
            return
        self._disconnect_undo_stack_signals(stack)
        try:
            self.undo_group.removeStack(stack)
        except RuntimeError:
            pass
        try:
            stack.setParent(None)
            stack.deleteLater()
        except RuntimeError:
            pass

    def remove_undo_stack_for_path(self, file_path: str) -> None:
        stack = self.undo_stacks.pop(file_path, None)
        self._detach_undo_stack(stack)
        self.update_undo_redo_actions()

    def clear_undo_stacks(self) -> None:
        for stack in list(self.undo_stacks.values()):
            self._detach_undo_stack(stack)
        self.undo_stacks.clear()
        self.update_undo_redo_actions()

    def register_undo_stack_for_path(self, file_path: str, stack: QUndoStack) -> None:
        if not file_path or stack is None:
            return
        existing_stack = self.undo_stacks.get(file_path)
        if existing_stack is not None and existing_stack is not stack:
            self._detach_undo_stack(existing_stack)
        stack.cleanChanged.connect(self._update_window_modified)
        stack.indexChanged.connect(self._bump_dirty_revision)
        stack.indexChanged.connect(lambda _index=0, path=file_path: self.mark_render_dirty(path))
        stack.indexChanged.connect(self.refresh_inpaint_tool_ui)
        stack.canUndoChanged.connect(lambda _can=False: self.update_undo_redo_actions())
        stack.canRedoChanged.connect(lambda _can=False: self.update_undo_redo_actions())
        try:
            if hasattr(self, "search_ctrl") and self.search_ctrl is not None:
                stack.indexChanged.connect(self.search_ctrl.on_undo_redo)
        except Exception:
            pass
        self.undo_stacks[file_path] = stack
        self.undo_group.addStack(stack)
        self.update_undo_redo_actions()

    def update_undo_redo_actions(self, *_args) -> None:
        if getattr(self, "_is_shutting_down", False):
            return
        buttons = []
        try:
            buttons = self.undo_tool_group.get_button_group().buttons()
        except Exception:
            buttons = []
        try:
            stack = self.undo_group.activeStack()
        except RuntimeError:
            return
        can_undo = bool(stack is not None and stack.canUndo())
        can_redo = bool(stack is not None and stack.canRedo())
        if len(buttons) >= 2:
            buttons[0].setEnabled(can_undo)
            buttons[1].setEnabled(can_redo)

    def _perform_toolbar_undo(self) -> None:
        stack = self.undo_group.activeStack()
        if stack is not None and stack.canUndo():
            self.undo_group.undo()

    def _perform_toolbar_redo(self) -> None:
        stack = self.undo_group.activeStack()
        if stack is not None and stack.canRedo():
            self.undo_group.redo()

    def render_dirty_paths(self, *, exclude_current: bool = False) -> list[str]:
        current = self._current_image_path()
        dirty_paths = []
        for file_path in self.image_files:
            if exclude_current and file_path == current:
                continue
            state = self.image_ctrl.ensure_page_state(file_path)
            if bool(state.get("render_dirty", False)):
                dirty_paths.append(file_path)
        return dirty_paths

    def mark_render_dirty(self, file_path: str | None = None) -> None:
        if getattr(self, "_is_shutting_down", False):
            return
        path = file_path or self._current_image_path()
        if not path:
            return
        state = self.image_ctrl.ensure_page_state(path)
        state["render_dirty"] = True
        self.refresh_render_dirty_ui()

    def mark_render_dirty_for_paths(self, paths: list[str] | tuple[str, ...] | set[str]) -> None:
        if getattr(self, "_is_shutting_down", False):
            return
        changed = False
        for path in paths or []:
            if path not in self.image_files:
                continue
            state = self.image_ctrl.ensure_page_state(path)
            if not state.get("render_dirty", False):
                state["render_dirty"] = True
                changed = True
        if changed:
            self.refresh_render_dirty_ui()

    def mark_all_render_dirty(self) -> None:
        self.mark_render_dirty_for_paths(list(self.image_files))

    def mark_render_clean(
        self,
        file_path: str,
        *,
        signature: str = "",
        rendered_at: str = "",
        output_path: str = "",
    ) -> None:
        if not file_path:
            return
        state = self.image_ctrl.ensure_page_state(file_path)
        state["render_dirty"] = False
        if signature:
            state["last_render_signature"] = signature
        if rendered_at:
            state["last_rendered_at"] = rendered_at
        if output_path:
            state["last_render_output_path"] = output_path
        self.refresh_render_dirty_ui()

    def refresh_render_dirty_ui(self) -> None:
        if getattr(self, "_is_shutting_down", False):
            return
        if self._render_dirty_ui_refresh_pending:
            return
        self._render_dirty_ui_refresh_pending = True

        def _apply() -> None:
            self._render_dirty_ui_refresh_pending = False
            if getattr(self, "_is_shutting_down", False):
                return
            if not hasattr(self, "output_dirty_label"):
                return
            dirty_count = len(self.render_dirty_paths())
            current_dirty = bool(
                self._current_image_path()
                and self.image_ctrl.ensure_page_state(self._current_image_path()).get("render_dirty", False)
            )
            archive_mode = is_single_archive_mode(self.get_resolved_export_settings())
            suffix = self.tr(" (Update Archive)") if archive_mode else ""
            self.rerender_current_button.setToolTip(self.tr("Rerender Current Image") + suffix)
            self.rerender_dirty_button.setToolTip(self.tr("Rerender Changed Images") + suffix)
            self.rerender_all_button.setToolTip(self.tr("Rerender All Images") + suffix)
            self.open_output_folder_button.setToolTip(self.tr("Open Output Folder"))
            self.rerender_current_button.setEnabled(bool(self.image_files) and current_dirty)
            self.rerender_dirty_button.setEnabled(dirty_count > 0)
            self.rerender_all_button.setEnabled(bool(self.image_files))
            self.open_output_folder_button.setEnabled(bool(self.image_files))
            if dirty_count:
                if hasattr(self, "render_dirty_badge"):
                    self.render_dirty_badge.setText(self.tr("Unapplied {count}").format(count=dirty_count))
                self.output_dirty_label.setText(
                    self.tr("{count} image(s) have unapplied render changes.").format(count=dirty_count)
                )
            else:
                if hasattr(self, "render_dirty_badge"):
                    self.render_dirty_badge.setText(self.tr("Up to date"))
                self.output_dirty_label.setText(self.tr("All render outputs are up to date."))

        QtCore.QTimer.singleShot(0, self, _apply)

    def refresh_box_delete_ui(self) -> None:
        try:
            text_selected = bool(self.image_viewer.get_selected_text_items())
            block_selected = bool(self.image_viewer.selected_rect)
        except Exception:
            text_selected = False
            block_selected = False
        if hasattr(self, "delete_button"):
            self.delete_button.setEnabled(text_selected)
        if hasattr(self, "delete_block_button"):
            self.delete_block_button.setEnabled(block_selected)

    def get_automatic_output_series_dir(
        self,
        base_dir: str,
        *,
        anchor_path: str | None = None,
    ) -> str:
        anchor = anchor_path
        if not anchor:
            anchor = self.image_files[0] if self.image_files else ""
        folder_name = resolve_series_folder_name(
            anchor,
            source_records=getattr(self, "export_source_by_path", {}),
            project_file=self.project_file,
            temp_dir=self.temp_dir,
        )
        return build_series_output_dir(base_dir, folder_name)

    def reset_automatic_output_reservations(self) -> None:
        self._automatic_output_dir_reservations = {}

    def get_reserved_automatic_output_series_dir(
        self,
        base_dir: str,
        *,
        anchor_path: str | None = None,
    ) -> str:
        output_dir = self.get_automatic_output_series_dir(base_dir, anchor_path=anchor_path)
        key = os.path.normcase(os.path.abspath(output_dir))
        cache = getattr(self, "_automatic_output_dir_reservations", None)
        if cache is None:
            cache = {}
            self._automatic_output_dir_reservations = cache
        reserved = cache.get(key)
        if reserved:
            return reserved
        reserved = reserve_unique_dir(output_dir)
        cache[key] = reserved
        return reserved

    def _get_automatic_output_page_metric(self, file_path: str) -> dict[str, object] | None:
        if not file_path:
            return None
        abs_path = os.path.abspath(file_path)
        try:
            ensure_path_materialized(abs_path)
        except Exception:
            pass
        try:
            stat_result = os.stat(abs_path)
        except OSError:
            return None
        cached = self._automatic_output_page_metrics_cache.get(abs_path)
        if (
            cached
            and cached.get("mtime_ns") == stat_result.st_mtime_ns
            and cached.get("byte_size") == stat_result.st_size
        ):
            return dict(cached["metric"])
        megapixels = 0.0
        try:
            with PILImage.open(abs_path) as image:
                width, height = image.size
            megapixels = (float(width) * float(height)) / 1_000_000.0
        except Exception:
            megapixels = 0.0
        metric = {
            "source_path": abs_path,
            "byte_size": int(stat_result.st_size),
            "megapixels": megapixels,
        }
        self._automatic_output_page_metrics_cache[abs_path] = {
            "mtime_ns": int(stat_result.st_mtime_ns),
            "byte_size": int(stat_result.st_size),
            "metric": dict(metric),
        }
        return metric

    def _collect_automatic_output_page_metrics(self) -> list[dict[str, object]]:
        metrics: list[dict[str, object]] = []
        for file_path in self.image_files:
            metric = self._get_automatic_output_page_metric(file_path)
            if metric is not None:
                metrics.append(metric)
        return metrics

    def _format_archive_estimate_summary(
        self,
        estimates: dict[str, dict[str, object]],
    ) -> str:
        if not estimates:
            return self.tr("Load pages to see automatic output estimates.")
        lines = [self.tr("Archive estimates (PNG / JPG / WEBP):")]
        for image_format in ("png", "jpg", "webp"):
            estimate = estimates.get(image_format)
            if not estimate:
                continue
            lines.append(
                self.tr("{name}: {size}, {time}, {ratio}").format(
                    name=image_format.upper(),
                    size=format_estimate_size_text(estimate.get("output_bytes")),
                    time=format_estimate_seconds_text(estimate.get("seconds", 0.0)),
                    ratio=format_estimate_ratio_text(estimate),
                )
            )
        return "\n".join(lines)

    def refresh_automatic_output_controls(self) -> None:
        if not hasattr(self, "settings_page") or self.settings_page is None:
            return
        if not hasattr(self, "output_target_combo"):
            return

        global_settings = dict(self.settings_page.get_export_settings())
        project_preferences = self.get_project_output_preferences()
        page_metrics = self._collect_automatic_output_page_metrics()
        use_global = bool(project_preferences.get("output_use_global", True))
        resolved_settings = resolve_automatic_output_settings(
            global_settings,
            None if use_global else project_preferences,
        )
        settings_ui = self.settings_page.ui
        resolved_target = str(resolved_settings.get("resolved_automatic_output_target", OUTPUT_TARGET_IMAGES))
        target_is_archive = resolved_target == OUTPUT_TARGET_ARCHIVE

        self._automatic_output_controls_updating = True
        try:
            control_enabled = bool(self.image_files) and not use_global

            blockers = [
                QtCore.QSignalBlocker(self.output_use_global_checkbox),
                QtCore.QSignalBlocker(self.output_target_combo),
                QtCore.QSignalBlocker(self.output_image_format_combo),
                QtCore.QSignalBlocker(self.output_archive_format_combo),
                QtCore.QSignalBlocker(self.output_archive_image_format_combo),
                QtCore.QSignalBlocker(self.output_archive_level_spinbox),
                QtCore.QSignalBlocker(settings_ui.automatic_output_target_combo),
                QtCore.QSignalBlocker(settings_ui.automatic_output_image_format_combo),
                QtCore.QSignalBlocker(settings_ui.automatic_output_archive_format_combo),
                QtCore.QSignalBlocker(settings_ui.automatic_output_archive_image_format_combo),
                QtCore.QSignalBlocker(settings_ui.automatic_output_archive_level_spinbox),
            ]

            self.output_use_global_checkbox.setChecked(use_global)
            self.output_use_global_checkbox.setEnabled(bool(self.image_files))
            self._set_combo_to_data(
                self.output_target_combo,
                str(
                    resolved_target
                    if use_global
                    else project_preferences.get("output_target", resolved_target)
                ),
            )
            self._set_combo_to_data(
                self.output_image_format_combo,
                str(
                    resolved_settings.get("resolved_automatic_output_image_format", "")
                    if use_global
                    else project_preferences.get(
                        "output_image_format",
                        resolved_settings.get("resolved_automatic_output_image_format", ""),
                    )
                ),
            )
            self._set_combo_to_data(
                self.output_archive_format_combo,
                str(
                    resolved_settings.get("resolved_automatic_output_archive_format", "")
                    if use_global
                    else project_preferences.get(
                        "output_archive_format",
                        resolved_settings.get("resolved_automatic_output_archive_format", ""),
                    )
                ),
            )
            self._set_combo_to_data(
                self.output_archive_image_format_combo,
                str(
                    resolved_settings.get("resolved_automatic_output_archive_image_format", "")
                    if use_global
                    else project_preferences.get(
                        "output_archive_image_format",
                        resolved_settings.get("resolved_automatic_output_archive_image_format", ""),
                    )
                ),
            )
            self.output_archive_level_spinbox.setValue(
                int(
                    resolved_settings.get("resolved_automatic_output_archive_compression_level", 6)
                    if use_global
                    else project_preferences.get(
                        "output_archive_compression_level",
                        resolved_settings.get("resolved_automatic_output_archive_compression_level", 6),
                    )
                )
            )
            self.output_target_combo.setEnabled(control_enabled)
            self.output_image_format_combo.setEnabled(control_enabled)
            self.output_archive_format_combo.setEnabled(control_enabled)
            self.output_archive_image_format_combo.setEnabled(control_enabled)
            self.output_archive_level_spinbox.setEnabled(control_enabled)

            self.output_image_format_row.setVisible(resolved_target == OUTPUT_TARGET_IMAGES)
            self.output_archive_format_row.setVisible(target_is_archive)
            self.output_archive_image_format_row.setVisible(target_is_archive)
            self.output_archive_level_row.setVisible(target_is_archive)
            self.output_quality_note_label.setVisible(True)
            self.output_archive_note_label.setVisible(target_is_archive)

            self._set_combo_to_data(
                settings_ui.automatic_output_target_combo,
                str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES)),
            )
            self._set_combo_to_data(
                settings_ui.automatic_output_image_format_combo,
                str(global_settings.get("automatic_output_image_format", "")),
            )
            self._set_combo_to_data(
                settings_ui.automatic_output_archive_format_combo,
                str(global_settings.get("automatic_output_archive_format", "")),
            )
            self._set_combo_to_data(
                settings_ui.automatic_output_archive_image_format_combo,
                str(global_settings.get("automatic_output_archive_image_format", "")),
            )
            settings_ui.automatic_output_archive_level_spinbox.setValue(
                int(global_settings.get("automatic_output_archive_compression_level", 6))
            )
            settings_ui.individual_format_widget.setVisible(
                str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
                == OUTPUT_TARGET_IMAGES
            )
            settings_ui.archive_format_widget.setVisible(
                str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
                == OUTPUT_TARGET_ARCHIVE
            )
            settings_ui.archive_image_format_widget.setVisible(
                str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
                == OUTPUT_TARGET_ARCHIVE
            )
            settings_ui.archive_level_widget.setVisible(
                str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
                == OUTPUT_TARGET_ARCHIVE
            )
            settings_ui.automatic_output_archive_note_label.setVisible(
                str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
                == OUTPUT_TARGET_ARCHIVE
            )

            del blockers
        finally:
            self._automatic_output_controls_updating = False

        if not page_metrics:
            no_pages_text = self.tr("Load pages to see automatic output estimates.")
            self.output_estimate_label.setText(no_pages_text)
            settings_ui.automatic_output_estimate_summary_label.setText(no_pages_text)
        elif is_individual_images_mode(resolved_settings):
            project_text = self.tr(
                "Images are saved individually at maximum quality.\nTranslated and cleaned images are exported."
            )
            self.output_estimate_label.setText(project_text)
            global_target = str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
            if global_target == OUTPUT_TARGET_IMAGES:
                settings_ui.automatic_output_estimate_summary_label.setText(project_text)
            else:
                global_estimates = estimate_archive_options_for_pages(
                    page_metrics,
                    int(global_settings.get("automatic_output_archive_compression_level", 6)),
                )
                settings_ui.automatic_output_estimate_summary_label.setText(
                    self._format_archive_estimate_summary(global_estimates)
                )
        else:
            project_estimates = estimate_archive_options_for_pages(
                page_metrics,
                int(
                    resolved_settings.get(
                        "resolved_automatic_output_archive_compression_level",
                        6,
                    )
                ),
            )
            self.output_estimate_label.setText(self._format_archive_estimate_summary(project_estimates))
            global_target = str(global_settings.get("automatic_output_target", OUTPUT_TARGET_IMAGES))
            if global_target == OUTPUT_TARGET_ARCHIVE:
                global_estimates = estimate_archive_options_for_pages(
                    page_metrics,
                    int(global_settings.get("automatic_output_archive_compression_level", 6)),
                )
                settings_ui.automatic_output_estimate_summary_label.setText(
                    self._format_archive_estimate_summary(global_estimates)
                )
            else:
                settings_ui.automatic_output_estimate_summary_label.setText(
                    self.tr(
                        "Images are saved individually at maximum quality.\nTranslated and cleaned images are exported."
                    )
                )
        self.refresh_render_dirty_ui()

    def _on_project_output_use_global_changed(self, state: int) -> None:
        if self._automatic_output_controls_updating:
            return
        use_global = bool(state)
        preferences = self.get_project_output_preferences()
        preferences["output_use_global"] = use_global
        preferences["output_target"] = str(
            self.output_target_combo.currentData() or preferences.get("output_target", OUTPUT_TARGET_IMAGES)
        )
        preferences["output_image_format"] = str(
            self.output_image_format_combo.currentData()
            or preferences.get("output_image_format", "")
        )
        preferences["output_archive_format"] = str(
            self.output_archive_format_combo.currentData()
            or preferences.get("output_archive_format", "")
        )
        preferences["output_archive_image_format"] = str(
            self.output_archive_image_format_combo.currentData()
            or preferences.get("output_archive_image_format", "")
        )
        preferences["output_archive_compression_level"] = int(
            self.output_archive_level_spinbox.value()
        )
        self.set_project_output_preferences(preferences, mark_dirty=True)

    def _on_project_output_selection_changed(self, *_args) -> None:
        if self._automatic_output_controls_updating:
            return
        preferences = self.get_project_output_preferences()
        preferences["output_use_global"] = False
        preferences["output_target"] = str(
            self.output_target_combo.currentData() or preferences.get("output_target", OUTPUT_TARGET_IMAGES)
        )
        preferences["output_image_format"] = str(
            self.output_image_format_combo.currentData()
            or preferences.get("output_image_format", "")
        )
        preferences["output_archive_format"] = str(
            self.output_archive_format_combo.currentData()
            or preferences.get("output_archive_format", "")
        )
        preferences["output_archive_image_format"] = str(
            self.output_archive_image_format_combo.currentData()
            or preferences.get("output_archive_image_format", "")
        )
        preferences["output_archive_compression_level"] = int(
            self.output_archive_level_spinbox.value()
        )
        self.set_project_output_preferences(preferences, mark_dirty=True)

    def _show_project_switch_locked_warning(self) -> None:
        Messages.show_warning(
            self,
            self.tr(
                "Project switching is unavailable while automatic processing is running.\n"
                "Cancel the current run or wait for it to finish first."
            ),
            duration=6,
            closable=True,
            source="batch",
        )

    def _has_project_glossary_draft(self) -> bool:
        getter = getattr(
            self.settings_page,
            "has_unpersisted_project_glossary_draft",
            None,
        )
        return bool(getter()) if callable(getter) else False

    def _confirm_project_glossary_draft_discard(self) -> bool:
        if not self._has_project_glossary_draft():
            return True
        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(QtWidgets.QMessageBox.Question)
        msg_box.setWindowTitle(self.tr("Unsaved Changes"))
        msg_box.setText(self.settings_page.ui.project_page.glossary_status_label.text())
        discard_btn = msg_box.addButton(
            self.tr("Don't Save"),
            QtWidgets.QMessageBox.ButtonRole.DestructiveRole,
        )
        cancel_btn = msg_box.addButton(
            self.tr("Cancel"),
            QtWidgets.QMessageBox.ButtonRole.RejectRole,
        )
        msg_box.setDefaultButton(cancel_btn)
        msg_box.exec()
        return msg_box.clickedButton() == discard_btn

    def _run_guarded_project_transition(self, proceed: Callable[[], None]) -> bool:
        try:
            self.text_ctrl._commit_pending_text_command()
        except Exception:
            pass

        if self._batch_active:
            self._show_project_switch_locked_warning()
            return False
        if getattr(getattr(self, "open_workspace_ctrl", None), "active", False):
            return False

        has_glossary_draft = self._has_project_glossary_draft()
        if has_glossary_draft:
            if not self._confirm_project_glossary_draft_discard():
                return False
            has_glossary_draft = False

        if not self.has_unsaved_changes():
            proceed()
            return True

        autosave_enabled = bool(
            self.settings_page.get_export_settings().get("project_autosave_enabled", False)
        )
        if autosave_enabled:
            self.project_ctrl.ensure_autosave_project_file_for_transition()
            return self.project_ctrl.thread_save_project(post_save_callback=proceed)

        msg_box = QtWidgets.QMessageBox(self)
        msg_box.setIcon(QtWidgets.QMessageBox.Question)
        msg_box.setWindowTitle(self.tr("Unsaved Changes"))
        message = self.tr("Save changes to this file?")
        if has_glossary_draft:
            message += "\n\n" + self.settings_page.ui.project_page.glossary_status_label.text()
        msg_box.setText(message)
        save_btn = msg_box.addButton(self.tr("Save"), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        dont_save_btn = msg_box.addButton(
            self.tr("Don't Save"), QtWidgets.QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_btn = msg_box.addButton(self.tr("Cancel"), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        msg_box.setDefaultButton(save_btn)
        msg_box.exec()
        clicked = msg_box.clickedButton()
        if clicked == save_btn:
            return self.project_ctrl.thread_save_project(post_save_callback=proceed)
        if clicked == dont_save_btn:
            proceed()
            return True
        if clicked == cancel_btn or clicked is None:
            return False
        return False

    def _reset_to_blank_project_workspace(self) -> None:
        self.project_ctrl.clear_recovery_checkpoint()
        self.image_ctrl.clear_state()
        self.series_ctrl.reset_series_context()
        self.project_kind = PROJECT_KIND_SINGLE
        self.central_stack.setCurrentWidget(self.drag_browser)
        if self.webtoon_mode:
            self.webtoon_toggle.setChecked(False)
        self.webtoon_mode = False
        self.show_main_page()
        self.project_ctrl.ensure_autosave_project_file_for_new_project()

    def _guarded_thread_load_images(self, paths: list[str]):
        """Load a new workspace only after the shared project-transition guard passes."""
        normalized_paths = [
            os.path.normpath(os.path.abspath(path))
            for path in (paths or [])
            if isinstance(path, str) and path
        ]
        if not normalized_paths:
            self._on_new_project_clicked()
            return

        project_paths = [path for path in normalized_paths if has_project_file_extension(path)]
        if project_paths:
            if len(normalized_paths) != 1:
                Messages.show_warning(
                    self,
                    self.tr(
                        "Project files cannot be opened together with other imported files.\n"
                        "Choose either a project file or image/document/archive files."
                    ),
                    duration=None,
                    closable=True,
                    source="project",
                )
                return
            self._guarded_thread_load_project(project_paths[0])
            return

        self._run_guarded_project_transition(
            lambda: self._open_regular_files(normalized_paths)
        )

    def _guarded_thread_load_project(self, path: str):
        normalized_path = os.path.normpath(os.path.abspath(path or ""))
        if not normalized_path:
            return
        if not has_project_file_extension(normalized_path):
            self._guarded_thread_load_images([normalized_path])
            return

        self._run_guarded_project_transition(
            lambda: self._open_project_by_type(normalized_path)
        )

    def _open_regular_files(self, normalized_paths: list[str]) -> None:
        self.series_ctrl.reset_series_context()
        self.project_kind = PROJECT_KIND_SINGLE
        self.image_ctrl.thread_load_images(normalized_paths)

    def _open_project_by_type(self, normalized_path: str) -> None:
        if is_series_project_file(normalized_path):
            self.series_ctrl.thread_load_series_project(normalized_path)
            return
        self.series_ctrl.reset_series_context()
        self.project_kind = PROJECT_KIND_SINGLE
        self.project_ctrl.thread_load_project(normalized_path)

    def _on_new_project_clicked(self):
        """Clear the app to initial state after the shared transition guard passes."""
        self._run_guarded_project_transition(self._reset_to_blank_project_workspace)

    def _open_latest_recent_project(self) -> None:
        entries = list(self.project_ctrl.get_recent_projects())
        removed_stale = False
        for entry in entries:
            recent_path = os.path.normpath(os.path.abspath(str(entry.get("path", "") or "")))
            if not recent_path:
                continue
            if os.path.isfile(recent_path):
                if removed_stale:
                    self.project_ctrl._refresh_home_screen()
                self._guarded_thread_load_project(recent_path)
                return
            self.project_ctrl.remove_recent_project(recent_path)
            removed_stale = True
        if removed_stale:
            self.project_ctrl._refresh_home_screen()
        self.show_home_screen()

    # Home screen helper methods

    def _open_project_from_home(self, path: str):
        """Load a project selected on the home screen."""
        if not path:
            return
        if not has_project_file_extension(path):
            self._guarded_thread_load_images([path])
            return
        self._guarded_thread_load_project(path)

    def _on_project_target_requested(self, target_path: str) -> None:
        if self._batch_active:
            self._show_project_switch_locked_warning()
            return
        self.project_ctrl.thread_change_project_file(target_path)

    def _on_home_remove_recent(self, path: str):
        """Persist removal of one entry from the recent list."""
        self.project_ctrl.remove_recent_project(path)

    def _on_home_clear_recent(self):
        """Persist clearing of the entire recent list."""
        self.project_ctrl.clear_recent_projects()

    def connect_rect_item_signals(self, rect_item, force_reconnect: bool = False): return self.rect_item_ctrl.connect_rect_item_signals(rect_item, force_reconnect=force_reconnect)
    def apply_inpaint_patches(self, patches): return self.image_ctrl.apply_inpaint_patches(patches)
    def render_settings(self): return self.text_ctrl.render_settings()
    def load_image(self, file_path: str) -> np.ndarray: return self.image_ctrl.load_image(file_path)
    def get_selected_page_paths(self) -> list[str]:
        selected_paths: list[str] = []
        seen: set[str] = set()
        for path in self.page_list.selected_file_paths():
            if isinstance(path, str) and path in self.image_files and path not in seen:
                selected_paths.append(path)
                seen.add(path)
        return selected_paths

    def _any_undo_dirty(self) -> bool:
        for stack in self.undo_stacks.values():
            try:
                if stack and not stack.isClean():
                    return True
            except Exception:
                continue
        return False

    def has_unsaved_changes(self) -> bool:
        return bool(self._manual_dirty) or self._any_undo_dirty()

    def _bump_dirty_revision(self, *_):
        self._dirty_revision += 1
        try:
            self.project_ctrl.notify_project_dirty_revision_changed()
        except Exception:
            pass

    def mark_project_dirty(self, *, render_dirty: bool = True):
        self._bump_dirty_revision()
        self._manual_dirty = True
        if render_dirty:
            self.mark_render_dirty()
        try:
            if getattr(self, "project_kind", PROJECT_KIND_SINGLE) == PROJECT_KIND_SERIES:
                self.series_ctrl.notify_active_child_dirty()
        except Exception:
            pass
        self._update_window_modified()

    def set_project_clean(self):
        self._manual_dirty = False
        for stack in self.undo_stacks.values():
            try:
                stack.setClean()
            except Exception:
                continue
        self._update_window_modified()

    def _update_window_modified(self):
        try:
            self.setWindowModified(self.has_unsaved_changes())
        except Exception:
            pass

    def _finish_close_after_save(self):
        self._skip_close_prompt = True
        self.close()

    def push_command(self, command):
        if self.undo_group.activeStack():
            self.undo_group.activeStack().push(command)

    def delete_selected_box(self):
        try:
            self.text_ctrl._commit_pending_text_command()
        except Exception:
            pass

        selected_text_items = self.image_viewer.get_selected_text_items()
        if selected_text_items:
            text_item = selected_text_items[-1]
            blk = self.text_ctrl._find_text_block_for_item(text_item)
            command = DeleteTextBoxCommand(self, text_item, blk, self.blk_list)
        elif self.image_viewer.selected_rect and self.curr_tblock:
            command = DeleteBoxesCommand(
                self,
                self.image_viewer.selected_rect,
                self.curr_tblock_item,
                self.curr_tblock,
                self.blk_list,
            )
        else:
            return

        stack = self.undo_group.activeStack()
        if stack:
            stack.push(command)
        else:
            command.redo()
            self.mark_project_dirty()
        self.refresh_box_delete_ui()

    def restore_text_blocks(self):
        if not self.webtoon_mode:
            if self.blk_list:
                self.pipeline.load_box_coords(self.blk_list)
            return

        manager = getattr(self.image_viewer, "webtoon_manager", None)
        page_idx = self.curr_img_idx
        if manager is None or not (0 <= page_idx < len(self.image_files)):
            if self.blk_list:
                self.pipeline.load_box_coords(self.blk_list)
            return

        page_y = manager.image_positions[page_idx]
        page_bottom = page_y + manager.image_heights[page_idx]

        current_page_blocks = []
        for blk in self.blk_list:
            if blk.xyxy is None or len(blk.xyxy) < 4:
                continue
            blk_y = blk.xyxy[1]
            blk_bottom = blk.xyxy[3]
            if (
                (blk_y >= page_y and blk_y < page_bottom)
                or (blk_bottom > page_y and blk_bottom <= page_bottom)
                or (blk_y < page_y and blk_bottom > page_bottom)
            ):
                current_page_blocks.append(blk)

        if current_page_blocks:
            self.pipeline.load_box_coords(current_page_blocks)

    def batch_mode_selected(self):
        self.disable_hbutton_group()
        self.translate_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.batch_report_ctrl.refresh_action_buttons()

    def manual_mode_selected(self):
        self.enable_hbutton_group()
        self.translate_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self.batch_report_ctrl.refresh_action_buttons()

    def on_manual_finished(self):
        self.loading.setVisible(False)
        self.enable_hbutton_group()

    def run_threaded(self, callback: Callable, result_callback: Callable=None,
                    error_callback: Callable=None, finished_callback: Callable=None,
                    *args, **kwargs):
        return self.task_runner_ctrl.run_threaded(
            callback, result_callback, error_callback, finished_callback, *args, **kwargs
        )

    def run_threaded_immediate(self, callback: Callable, result_callback: Callable=None,
                              error_callback: Callable=None, finished_callback: Callable=None,
                              *args, **kwargs):
        return self.task_runner_ctrl.run_threaded_immediate(
            callback, result_callback, error_callback, finished_callback, *args, **kwargs
        )

    def run_threaded_with_progress(
        self,
        callback: Callable,
        progress_callback: Callable,
        result_callback: Callable = None,
        error_callback: Callable = None,
        finished_callback: Callable = None,
        *args,
        _discarded_callback: Callable = None,
        **kwargs,
    ):
        return self.task_runner_ctrl.run_threaded_with_progress(
            callback,
            progress_callback,
            result_callback,
            error_callback,
            finished_callback,
            *args,
            _discarded_callback=_discarded_callback,
            **kwargs,
        )

    def clear_operation_queue(self):
        self.task_runner_ctrl.clear_operation_queue()

    def cancel_current_task(self):
        if getattr(self, "_batch_archive_finalizing", False):
            return
        self._batch_pause_requested = False
        callback = getattr(self, "_active_batch_operation_callback", None)
        cancel_operation = getattr(self.task_runner_ctrl, "cancel_operation", None)
        if (
            self._batch_active
            and getattr(self, "_active_batch_callback_token", None) is not None
        ):
            if callback is not None and callable(cancel_operation):
                self._batch_cancel_requested = True
                if cancel_operation(callback):
                    ComicTranslate._invalidate_runtime_page_follow(self)
                    return
                self._batch_cancel_requested = False
            return
        self.task_runner_ctrl.cancel_current_task()

    def is_current_task_cancelled(self) -> bool:
        worker = getattr(self, "current_worker", None)
        return bool(
            self._batch_cancel_requested
            or self._batch_pause_requested
            or (worker and worker.is_cancelled)
        )

    def request_current_batch_pause(self) -> bool:
        if not self._batch_active:
            return False
        self._batch_pause_requested = True
        callback = getattr(self, "_active_batch_operation_callback", None)
        cancel_operation = getattr(self.task_runner_ctrl, "cancel_operation", None)
        if getattr(self, "_active_batch_callback_token", None) is not None:
            if callback is not None and callable(cancel_operation):
                cancel_operation(callback)
                ComicTranslate._invalidate_runtime_page_follow(self)
        else:
            worker = getattr(self, "current_worker", None)
            if worker:
                worker.cancel()
            self.clear_operation_queue()
        panel = getattr(self, "pipeline_status_panel", None)
        update_event = getattr(panel, "update_event", None)
        if self._batch_active and callable(update_event):
            update_event({
                "phase": "pipeline",
                "service": "batch",
                "status": "running",
                "step_key": "pause",
                "message": self.tr("일시정지 요청됨. 현재 안전 지점에서 멈춥니다."),
                "panel_state": "running",
            })
        return True

    def is_current_batch_pause_requested(self) -> bool:
        return bool(self._batch_pause_requested)

    def report_runtime_progress(self, payload: dict[str, Any]):
        if not isinstance(payload, dict):
            return
        if getattr(self, "_is_shutting_down", False):
            return
        try:
            token = getattr(self, "_active_batch_callback_token", None)
            self.runtime_progress_update.emit(dict(payload), token)
        except Exception:
            logger.debug("Failed to queue runtime progress update.", exc_info=True)

    @QtCore.Slot(dict, object)
    def _on_queued_runtime_progress(self, payload: dict, callback_token: object | None):
        if callback_token is not getattr(self, "_active_batch_callback_token", None):
            return
        if (
            callback_token is not None
            and getattr(self, "_active_batch_operation_callback", None) is None
            and payload.get("step_key") != "finalizing_archive"
        ):
            return
        self.on_runtime_progress_update(payload)

    def _ensure_automatic_progress_dialog(self):
        return self.pipeline_status_panel

    def _prepare_intermediate_preview_run(self, run_type: str) -> None:
        self._intermediate_preview_disabled_notices = set()

    def _cleanup_intermediate_preview_run(self, *, keep_failed: bool = False) -> None:
        self._intermediate_preview_disabled_notices = set()

    def _show_automatic_progress_dialog(self, selected_paths: list[str], run_type: str):
        self._automatic_progress_tracker.reset(page_total=len(selected_paths), run_type=run_type)
        self._last_runtime_preview_path = ""
        self._last_runtime_preview_kind = ""
        self._last_runtime_preview_page_index = None
        self._last_batch_output_root = ""
        panel = self._ensure_automatic_progress_dialog()
        panel.prepare_for_new_run()
        panel.set_output_root("")
        self.set_pipeline_overlay_active(True)
        self.on_runtime_progress_update({
            "phase": "gemma_startup",
            "service": "gemma",
            "status": "starting",
            "step_key": "queue",
            "message": self.tr("Gemma와 OCR 준비를 확인하는 중..."),
            "page_total": len(selected_paths),
            "page_index": 0,
            "image_name": os.path.basename(selected_paths[0]) if selected_paths else "",
            "panel_state": "running",
            "panel_message_level": "info",
        })
        panel.show()
        panel.raise_()

    @QtCore.Slot(dict)
    def on_runtime_progress_update(self, payload: dict):
        if not isinstance(payload, dict):
            return
        if getattr(self, "_is_shutting_down", False):
            return
        if self._batch_cancel_requested:
            phase = str(payload.get("phase") or "").strip().lower()
            status = str(payload.get("status") or "").strip().lower()
            terminal_phases = {"done"}
            terminal_statuses = {"cancelled", "failed", "completed"}
            passthrough_statuses = {"cancelling"}
            if phase not in terminal_phases and status not in terminal_statuses:
                if status not in passthrough_statuses:
                    return
        event = self._automatic_progress_tracker.enrich(payload)
        if str(event.get("step_key") or "") == "finalizing_archive":
            self.progress_bar.setVisible(True)
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            self.progress_bar.setFormat(self.tr("Finalizing archive... %p%"))
        preview_path = str(event.get("preview_path") or "").strip()
        preview_kind = str(event.get("preview_kind") or "").strip()
        page_index = event.get("page_index")
        if (
            preview_path
            and preview_kind == "source_fallback"
            and self._last_runtime_preview_path
            and self._last_runtime_preview_page_index == page_index
            and self._last_runtime_preview_kind != "source_fallback"
        ):
            event.pop("preview_path", None)
            preview_path = ""
        if preview_path:
            self._last_runtime_preview_path = preview_path
            self._last_runtime_preview_kind = preview_kind
            self._last_runtime_preview_page_index = page_index
        self._follow_runtime_page(event)
        self._ensure_automatic_progress_dialog().update_event(event)
        self._log_runtime_progress(event)

    def _follow_runtime_page(self, event: dict[str, Any]) -> None:
        if str(event.get("phase") or "") != "pipeline":
            return
        if str(event.get("status") or "").strip().lower() not in {"running", "completed"}:
            return
        if (
            getattr(self, "_active_batch_operation_callback", None) is None
            or getattr(self, "_batch_cancel_requested", False)
            or getattr(self, "_batch_pause_requested", False)
            or getattr(self, "_batch_failed", False)
            or getattr(self, "_runtime_following_page", False)
        ):
            return

        # 진행 순번은 실행 시작 시 고른 페이지 목록을 기준으로 한다.
        batch_paths = self.selected_batch
        ordinal = event.get("page_index")
        if (
            type(ordinal) is not int
            or not 0 <= ordinal < len(batch_paths)
            or event.get("page_total", len(batch_paths)) != len(batch_paths)
        ):
            return
        path = batch_paths[ordinal]
        if self.image_files.count(path) != 1:
            return
        index = self.image_files.index(path)

        self._runtime_following_page = True
        try:
            image_ctrl = getattr(self, "image_ctrl", None)
            if not getattr(self, "webtoon_mode", False):
                if image_ctrl is not None:
                    image_ctrl._run_async_nav_load(index, switch_page=False)
                return
            if index == getattr(self, "curr_img_idx", -1):
                return
            page_list = getattr(self, "page_list", None)
            if page_list is not None:
                was_blocked = page_list.blockSignals(True)
                try:
                    page_list.setCurrentRow(index)
                finally:
                    page_list.blockSignals(was_blocked)
            self.curr_img_idx = index
            viewer = getattr(self, "image_viewer", None)
            if viewer is not None:
                viewer.scroll_to_page(index)
            if image_ctrl is not None:
                image_ctrl.highlight_card(index)
        except Exception:
            logger.debug("Failed to follow runtime page index %s.", index, exc_info=True)
        finally:
            self._runtime_following_page = False

    def _invalidate_runtime_page_follow(self, *, keep_path: str | None = None):
        invalidate = getattr(getattr(self, "image_ctrl", None), "invalidate_runtime_nav_load", None)
        if callable(invalidate):
            invalidate(keep_path=keep_path)

    def _log_runtime_progress(self, event: dict):
        logger.info(
            "Runtime progress: phase=%s service=%s step=%s status=%s page=%s/%s image=%s elapsed=%s eta=%s finish_at=%s",
            event.get("phase", ""),
            event.get("service", ""),
            event.get("step_key", ""),
            event.get("status", ""),
            (int(event.get("page_index", 0)) + 1) if event.get("page_index") is not None else "-",
            event.get("page_total", "-"),
            event.get("image_name", ""),
            event.get("elapsed_text", ""),
            event.get("eta_text", ""),
            event.get("eta_finish_at_local", ""),
        )

    def _on_automatic_progress_cancel(self):
        if getattr(self, "_batch_archive_finalizing", False):
            return
        self._batch_pause_requested = False
        self.cancel_current_task()
        self._ensure_automatic_progress_dialog().update_event({
            "phase": "pipeline",
            "service": "batch",
            "status": "cancelling",
            "step_key": "cancel",
            "message": self.tr("취소 중..."),
            "panel_state": "cancelling",
        })

    def _on_automatic_progress_retry(self):
        if self._batch_active or not self._last_batch_request_paths:
            return
        retry_paths = self.batch_report_ctrl.get_latest_retry_paths()
        if retry_paths:
            self._start_batch_process_for_paths(retry_paths, run_type=self._last_batch_run_type)

    def _on_automatic_progress_open_settings(self):
        self.show_settings_page()
        try:
            ui = self.settings_page.ui
            target_index = ui.nav_index_for_title(
                self._automatic_progress_settings_target,
                fallback=ui.nav_index_for_title(
                    self.tr("Gemma Local Server Settings"),
                    fallback=0,
                ),
            )
            if len(ui.nav_cards) > target_index:
                ui.on_nav_clicked(target_index, ui.nav_cards[target_index])
        except Exception:
            logger.debug("Failed to focus local service settings page.", exc_info=True)

    def run_finish_only(self, finished_callback: Callable, error_callback: Callable = None):
        self.task_runner_ctrl.run_finish_only(finished_callback, error_callback)

    def default_error_handler(self, error_tuple: Tuple):
        exctype, value, traceback_str = error_tuple

        if getattr(self, "_is_shutting_down", False):
            return

        if issubclass(exctype, OperationCancelledError):
            if self._batch_pause_requested and not self._batch_cancel_requested:
                self.pipeline_status_panel.update_event({
                    "phase": "pipeline",
                    "status": "running",
                    "service": "batch",
                    "message": self.tr("일시정지 중..."),
                    "panel_state": "running",
                })
                self.set_pipeline_overlay_active(False)
                self.loading.setVisible(False)
                return
            self.pipeline_status_panel.update_event({
                "phase": "done",
                "status": "cancelled",
                "service": "batch",
                "message": self.tr("작업이 취소되었습니다."),
                "panel_state": "cancelled",
            })
            self.set_pipeline_overlay_active(False)
            self.loading.setVisible(False)
            return

        if issubclass(exctype, ImageResourceLimitError):
            message = self.tr(
                "The image cannot be processed safely. The supported limit is {pixels} pixels, and memory is checked before the pipeline starts."
            ).replace("{pixels}", f"{MAX_IMAGE_PIXELS:,}")
            detail = str(value)
            if self._batch_active:
                self._batch_failed = True
                self._last_batch_failure_detail = detail
                self.on_runtime_progress_update({
                    "phase": "error",
                    "service": "batch",
                    "status": "failed",
                    "step_key": "image_preflight",
                    "message": message,
                    "detail": detail,
                    "page_total": len(self._last_batch_request_paths),
                    "page_index": 0,
                    "image_name": "",
                    "panel_state": "failed",
                    "panel_message_level": "error",
                })
                self.loading.setVisible(False)
                return
            Messages.show_error(
                self,
                f"{message}\n{detail}",
                duration=None,
                closable=True,
                source="batch",
            )
            self.loading.setVisible(False)
            self.enable_hbutton_group()
            return

        if issubclass(exctype, PdfImportError):
            messages = {
                "PDF_PASSWORD_REQUIRED": self.tr(
                    "This PDF is password-protected. Password entry is not supported yet."
                ),
                "PDF_SOURCE_CHANGED": self.tr(
                    "The PDF changed after it was imported. Remove it and import it again."
                ),
                "PDF_PAGE_PLAN_FAILED": self.tr(
                    "The PDF page structure could not be read safely."
                ),
                "PDF_PAGE_MATERIALIZATION_FAILED": self.tr(
                    "A PDF page could not be prepared without violating the import quality checks."
                ),
                "PDF_DISK_SPACE_INSUFFICIENT": self.tr(
                    "There is not enough free disk space to prepare all selected PDF pages."
                ),
                "PDF_RESOURCE_LIMIT": self.tr(
                    "The PDF exceeds the supported import resource limits."
                ),
            }
            message = messages.get(value.code, self.tr("The PDF could not be imported."))
            if value.page_index is not None:
                page_text = self.tr(" Page {page}.").replace(
                    "{page}", str(value.page_index + 1)
                )
                message = f"{message}{page_text}"
            if self._batch_active:
                self._batch_failed = True
                self._last_batch_failure_detail = message
                self.on_runtime_progress_update({
                    "phase": "error",
                    "service": "batch",
                    "status": "failed",
                    "step_key": "error",
                    "message": self.tr("PDF page preparation failed before processing started."),
                    "detail": message,
                    "page_total": len(self._last_batch_request_paths),
                    "page_index": value.page_index or 0,
                    "image_name": "",
                    "panel_state": "failed",
                    "panel_message_level": "error",
                })
                self.loading.setVisible(False)
                return
            Messages.show_error_with_copy(self, self.tr("PDF Import Error"), message, message)
            self.loading.setVisible(False)
            self.enable_hbutton_group()
            return

        if self._batch_active:
            if self._batch_cancel_requested:
                self.pipeline_status_panel.update_event({
                    "phase": "done",
                    "status": "cancelled",
                    "service": "batch",
                    "message": self.tr("작업이 취소되었습니다."),
                    "panel_state": "cancelled",
                })
                self.set_pipeline_overlay_active(False)
                self.loading.setVisible(False)
                return
            self._batch_failed = True
            self._last_batch_failure_detail = str(value)
            service_name = getattr(value, "service_name", "Gemma") if isinstance(value, BaseException) else "Gemma"
            self._automatic_progress_settings_target = getattr(value, "settings_page_name", self.tr("Gemma Local Server Settings"))
            service_key = _runtime_service_event_key(service_name)
            self.on_runtime_progress_update({
                "phase": "error",
                "service": service_key,
                "status": "failed",
                "step_key": "error",
                "message": self.tr("자동번역 준비 또는 실행에 실패했습니다."),
                "detail": str(value),
                "page_total": len(self._last_batch_request_paths),
                "page_index": 0,
                "image_name": os.path.basename(self._last_batch_request_paths[0]) if self._last_batch_request_paths else "",
                "panel_state": "failed",
                "panel_message_level": "error",
            })
            self.loading.setVisible(False)
            return

        if issubclass(exctype, LocalServiceError):
            if issubclass(exctype, LocalServiceSetupError):
                error_kind = "setup"
            elif issubclass(exctype, LocalServiceConnectionError):
                error_kind = "connection"
            else:
                error_kind = "response"
            Messages.show_local_service_error(
                self,
                details=str(value),
                service_name=getattr(value, "service_name", "PaddleOCR VL"),
                settings_page_name=getattr(
                    value,
                    "settings_page_name",
                    self.tr("PaddleOCR VL Settings"),
                ),
                error_kind=error_kind,
            )

        # Handle HTTP Errors (Server-side)
        elif issubclass(exctype, requests.exceptions.HTTPError):
            response = value.response
            if response is not None:
                status_code = response.status_code
                
                # Content Flagged / Moderation Blocked
                if status_code == 400:
                    try:
                        detail = response.json().get('detail', {})
                        err_type = detail.get('type') if isinstance(detail, dict) else ""
                        if err_type == 'CONTENT_FLAGGED_UNSAFE':
                            Messages.show_content_flagged_error(self)
                            self.loading.setVisible(False)
                            self.enable_hbutton_group()
                            return
                    except Exception:
                        pass # Fall through if parsing fails
                        
                # Server Errors (5xx)
                if 500 <= status_code < 600:
                    # Try to determine context from error type for better messaging
                    context = None
                    try:
                        detail = response.json().get('detail', {})
                        if isinstance(detail, dict):
                            err_type = detail.get('type', '')
                            if 'OCR' in err_type:
                                context = 'ocr'
                            elif 'TRANSLAT' in err_type:
                                context = 'translation'
                    except Exception:
                        pass
                    
                    Messages.show_server_error(self, status_code, context)
                    self.loading.setVisible(False)
                    self.enable_hbutton_group()
                    return

            # If not handled above, fall through to generic error (with traceback)
            error_msg = f"An error occurred:\n{exctype.__name__}: {value}"
            error_msg_trcbk = f"An error occurred:\n{exctype.__name__}: {value}\n\nTraceback:\n{traceback_str}"
            Messages.show_error_with_copy(self, self.tr("Error"), error_msg, error_msg_trcbk)

        # Handle Network Errors (Connection, Timeout, etc.)
        elif issubclass(exctype, requests.exceptions.RequestException):
            Messages.show_network_error(self)

        else:
            error_msg = f"An error occurred:\n{exctype.__name__}: {value}"
            error_msg_trcbk = f"An error occurred:\n{exctype.__name__}: {value}\n\nTraceback:\n{traceback_str}"
            print(error_msg_trcbk)
            Messages.show_error_with_copy(self, self.tr("Error"), error_msg, error_msg_trcbk)

        self.loading.setVisible(False)
        self.enable_hbutton_group()

    def _start_batch_report(self, batch_paths: list[str], run_type: str = "batch"):
        from modules.utils.paths import get_log_dir

        self.batch_report_ctrl.start_batch_report(
            batch_paths,
            run_type=run_type,
            run_report_log_dir=get_log_dir("runs"),
        )

    def _finalize_batch_report(
        self,
        was_cancelled: bool,
        *,
        processing_status: str | None = None,
        processing_error: dict[str, object] | None = None,
        application_cleanup_status: str = "not_observed",
        application_cleanup_errors: list[dict[str, str]] | None = None,
        archive_status: str = "not_applicable",
        auto_export_result: dict[str, object] | None = None,
    ):
        if processing_error is None and processing_status == "failed":
            detail = str(getattr(self, "_last_batch_failure_detail", "") or "")
            if detail:
                processing_error = {
                    "error_type": "BatchProcessingError",
                    "message": detail[:1024],
                }
        return self.batch_report_ctrl.finalize_batch_report(
            was_cancelled,
            processing_status=processing_status,
            processing_error=processing_error,
            application_cleanup_status=application_cleanup_status,
            application_cleanup_errors=application_cleanup_errors,
            archive_status=archive_status,
            auto_export_result=auto_export_result,
        )

    def show_latest_batch_report(self):
        self.batch_report_ctrl.show_latest_batch_report()

    def register_batch_skip(self, image_path: str, skip_reason: str, error: str):
        self.batch_report_ctrl.register_batch_skip(image_path, skip_reason, error)

    def register_batch_output(self, image_path: str, output_path: str) -> bool:
        return self.batch_report_ctrl.register_batch_output(image_path, output_path)

    def register_batch_source_unit_outcomes(
        self,
        output_page_image_path: str,
        source_units: list[dict[str, Any]] | None,
        *,
        status: str = "observed",
        reason_code: str | None = None,
    ) -> bool:
        return self.batch_report_ctrl.register_batch_source_unit_outcomes(
            output_page_image_path,
            source_units,
            status=status,
            reason_code=reason_code,
        )

    def register_batch_telemetry(self, telemetry: object) -> bool:
        return self.batch_report_ctrl.register_batch_telemetry(telemetry)

    def _sync_txt_md_project_state(self) -> None:
        if self.webtoon_mode:
            manager = getattr(self.image_viewer, "webtoon_manager", None)
            scene_mgr = getattr(manager, "scene_item_manager", None) if manager is not None else None
            if scene_mgr is not None:
                scene_mgr.save_all_scene_items_to_states()
        else:
            self.image_ctrl.save_current_image_state()

    def _ensure_txt_md_ready(self) -> bool:
        if not self.image_files:
            Messages.show_info(
                self,
                self.tr("No pages are loaded for TXT/MD import or export."),
                duration=5,
                closable=True,
                source="txt_md",
            )
            return False

        duplicates = find_duplicate_page_names(self.image_files)
        if duplicates:
            Messages.show_warning(
                self,
                self.tr(
                    "TXT/MD import and export require unique page file names.\nRename duplicate pages first.\nDuplicates:\n{names}"
                ).format(names="\n".join(duplicates)),
                duration=None,
                closable=True,
                source="txt_md",
            )
            return False
        return True

    def _txt_md_default_dir(self) -> str:
        return self.project_ctrl._get_default_export_dir()

    def _txt_md_bundle_name(self) -> str:
        return self.project_ctrl._get_export_bundle_name()

    def _txt_md_save_path(self, target: str, suffix: str) -> str:
        return os.path.join(
            self._txt_md_default_dir(),
            f"{self._txt_md_bundle_name()}_{target}{suffix}",
        )

    def _txt_md_auto_save_path(self, target: str, suffix: str) -> str:
        series_dir = self.get_reserved_automatic_output_series_dir(
            self._txt_md_default_dir(),
            anchor_path=self.image_files[0] if self.image_files else "",
        )
        return reserve_unique_path(os.path.join(series_dir, f"{self._txt_md_bundle_name()}_{target}{suffix}"))

    def _write_txt_md_exchange(
        self,
        target: str,
        suffix: str,
        page_paths: list[str],
        *,
        save_path: str | None = None,
    ) -> str:
        page_entries = collect_page_entries(page_paths, self.image_states, target)
        target_path = save_path or self._txt_md_save_path(target, suffix)
        return dump_exchange_text(target_path, page_entries)

    def export_source_exchange(self, suffix: str) -> None:
        if not self._ensure_txt_md_ready():
            return

        self._sync_txt_md_project_state()
        try:
            save_path = self._write_txt_md_exchange("source", suffix, list(self.image_files))
        except Exception as exc:
            error_text = traceback.format_exc()
            Messages.show_error_with_copy(
                self,
                self.tr("TXT/MD Export Failed"),
                self.tr("Failed to export source text."),
                error_text,
            )
            logger.exception("Failed to export source exchange file: %s", exc)
            return

        Messages.show_success(
            self,
            self.tr("Exported source text to:\n{path}").format(path=save_path),
            duration=None,
            closable=True,
            source="txt_md",
        )

    def _refresh_after_translation_import(self, matched_paths: list[str]) -> None:
        if not matched_paths:
            return

        current_file = None
        if 0 <= self.curr_img_idx < len(self.image_files):
            current_file = self.image_files[self.curr_img_idx]

        for file_path in matched_paths:
            stack = self.undo_stacks.get(file_path)
            if stack is not None:
                stack.clear()
                stack.setClean()

        if current_file not in matched_paths:
            return

        if self.webtoon_mode:
            manager = getattr(self.image_viewer, "webtoon_manager", None)
            scene_mgr = getattr(manager, "scene_item_manager", None) if manager is not None else None
            if (
                scene_mgr is not None
                and manager is not None
                and 0 <= self.curr_img_idx < len(self.image_files)
                and self.curr_img_idx in manager.loaded_pages
            ):
                scene_mgr.unload_page_scene_items(self.curr_img_idx)
                scene_mgr.load_page_scene_items(self.curr_img_idx)
                self.text_ctrl.clear_text_edits()
        else:
            self.image_ctrl.on_render_state_ready(current_file)

    def _build_translation_import_message(self, all_matched: bool, match_result: dict[str, list[str]]) -> str:
        if all_matched:
            return self.tr("Translation imported and matched successfully.")

        lines = [
            self.tr(
                "Imported TXT/MD content was only partially matched. Make sure the file follows the exported exchange format."
            )
        ]
        if match_result["missing_pages"]:
            lines.append("")
            lines.append(self.tr("Missing pages:"))
            lines.extend(match_result["missing_pages"])
        if match_result["unexpected_pages"]:
            lines.append("")
            lines.append(self.tr("Unexpected pages:"))
            lines.extend(match_result["unexpected_pages"])
        if match_result["unmatched_pages"]:
            lines.append("")
            lines.append(self.tr("Unmatched pages:"))
            lines.extend(match_result["unmatched_pages"])
        return "\n".join(lines).strip()

    def import_translation_exchange(self, suffix: str) -> None:
        if not self._ensure_txt_md_ready():
            return

        self._sync_txt_md_project_state()
        file_filter = (
            self.tr("TXT Files (*.txt *.TXT)")
            if suffix == ".txt"
            else self.tr("Markdown Files (*.md *.MD)")
        )
        selected_file, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            self.tr("Import Translation"),
            self._txt_md_default_dir(),
            file_filter,
        )
        if not selected_file:
            return

        try:
            parsed_pages = parse_translation_exchange_file(selected_file)
            page_name_to_blocks: dict[str, list[TextBlock]] = {}
            page_name_to_path: dict[str, str] = {}
            for file_path in self.image_files:
                state = self.image_ctrl.ensure_page_state(file_path)
                page_name = page_name_from_path(file_path)
                page_name_to_blocks[page_name] = state.get("blk_list", []) or []
                page_name_to_path[page_name] = file_path

            all_matched, match_result = apply_translation_pages(
                parsed_pages,
                page_name_to_blocks,
                translation_rules=self.settings_page.get_translation_result_dictionary_rules(),
            )
            matched_paths = [
                page_name_to_path[name]
                for name in match_result["matched_pages"]
                if name in page_name_to_path
            ]
            if matched_paths:
                self.text_ctrl.rebuild_text_items_state_for_paths(matched_paths)
                self._refresh_after_translation_import(matched_paths)
                self.mark_render_dirty_for_paths(matched_paths)
                self.mark_project_dirty()

            message = self._build_translation_import_message(all_matched, match_result)
            icon = (
                QtWidgets.QMessageBox.Icon.Information
                if all_matched
                else QtWidgets.QMessageBox.Icon.Warning
            )
            msg_box = QtWidgets.QMessageBox(self)
            msg_box.setIcon(icon)
            msg_box.setWindowTitle(self.tr("Import Translation"))
            msg_box.setText(message)
            msg_box.exec()
        except Exception:
            Messages.show_error_with_copy(
                self,
                self.tr("TXT/MD Import Failed"),
                self.tr("Failed to import translation text."),
                traceback.format_exc(),
            )

    def _run_txt_md_auto_exports(
        self,
        page_paths: list[str],
        *,
        attempt: bool = True,
        reason_code: str | None = None,
        export_settings: dict[str, object] | None = None,
    ) -> dict[str, object]:
        try:
            export_settings = (
                dict(export_settings)
                if export_settings is not None
                else self.settings_page.get_export_settings()
            )
        except Exception as exc:
            logger.warning("Could not read automatic TXT/MD export settings.", exc_info=True)
            return {
                "status": "not_observed",
                "selected_targets": [],
                "completed_targets": [],
                "failed_target": None,
                "reason_code": "auto_export_settings_not_observed",
                "error": {
                    "phase": "auto_txt_md_settings",
                    "error_type": type(exc).__name__,
                    "reason_code": "auto_export_settings_not_observed",
                    "message": str(exc)[:1024],
                },
            }
        targets = []
        if export_settings.get("auto_export_source_txt"):
            targets.append(("source", ".txt"))
        if export_settings.get("auto_export_source_md"):
            targets.append(("source", ".md"))
        if export_settings.get("auto_export_translation_txt"):
            targets.append(("translation", ".txt"))
        if export_settings.get("auto_export_translation_md"):
            targets.append(("translation", ".md"))
        selected_targets = [f"{target}{suffix}" for target, suffix in targets]
        result: dict[str, object] = {
            "status": "not_applicable" if not targets else "not_attempted",
            "selected_targets": selected_targets,
            "completed_targets": [],
            "reason_code": "no_auto_export_targets" if not targets else reason_code,
            "failed_target": None,
            "error": None,
        }
        if not targets:
            return result
        if not attempt:
            result["reason_code"] = reason_code or "run_not_export_eligible"
            return result
        if not page_paths:
            result["status"] = "not_observed"
            result["reason_code"] = "completed_pages_not_observed"
            return result
        try:
            if not self._ensure_txt_md_ready():
                result["status"] = "not_observed"
                result["reason_code"] = "txt_md_readiness_not_observed"
                return result
        except Exception as exc:
            logger.warning("Could not determine TXT/MD export readiness.", exc_info=True)
            result.update(
                {
                    "status": "not_observed",
                    "reason_code": "txt_md_readiness_not_observed",
                    "error": {
                        "phase": "auto_txt_md_readiness",
                        "error_type": type(exc).__name__,
                        "reason_code": "txt_md_readiness_not_observed",
                        "message": str(exc)[:1024],
                    },
                }
            )
            return result

        completed_targets: list[str] = []
        for target, suffix in targets:
            target_id = f"{target}{suffix}"
            try:
                self._write_txt_md_exchange(
                    target,
                    suffix,
                    page_paths,
                    save_path=self._txt_md_auto_save_path(target, suffix),
                )
                completed_targets.append(target_id)
            except Exception as exc:
                logger.exception("Automatic TXT/MD export failed for %s%s", target, suffix)
                Messages.show_warning(
                    self,
                    self.tr("Automatic TXT/MD export failed for {target}{suffix}.").format(
                        target=target,
                        suffix=suffix,
                    ),
                    duration=None,
                    closable=True,
                    source="txt_md",
                )
                result.update(
                    {
                        "status": "failed",
                        "completed_targets": completed_targets,
                        "failed_target": target_id,
                        "reason_code": "auto_export_write_failed",
                        "error": {
                            "phase": "auto_txt_md_export",
                            "error_type": type(exc).__name__,
                            "reason_code": "auto_export_write_failed",
                            "message": str(exc)[:1024],
                        },
                    }
                )
                return result
        result.update({"status": "completed", "completed_targets": completed_targets})
        return result

    def _archive_source_for_page(self, file_path: str) -> str:
        state = self.image_states.get(file_path, {})
        summary = state.get("processing_summary", {}) if isinstance(state, dict) else {}
        for key in ("translated_page_image_path", "translated_image_path"):
            translated_path = str(summary.get(key, "") or "").strip()
            if translated_path and os.path.isfile(translated_path):
                if os.path.splitext(translated_path)[1].lower() not in {".zip", ".cbz", ".pdf"}:
                    return translated_path
        try:
            ensure_path_materialized(file_path)
        except Exception:
            pass
        if file_path and os.path.isfile(file_path):
            return file_path
        return ""

    def _write_archive_stage_page(
        self,
        *,
        source_path: str,
        output_path: str,
        export_settings: dict[str, object],
    ) -> None:
        with PILImage.open(source_path) as image:
            rgb = image.convert("RGB")
            write_archive_image(
                output_path,
                np.asarray(rgb),
                resolved_settings=export_settings,
            )

    def _fallback_archive_output_dir(self, page_paths: list[str], source_paths: list[str]) -> str:
        for file_path in page_paths or []:
            state = self.image_states.get(file_path, {})
            summary = state.get("processing_summary", {}) if isinstance(state, dict) else {}
            export_root = str(summary.get("export_root", "") or "").strip()
            if export_root:
                return export_root
        if source_paths:
            source_dir = os.path.dirname(source_paths[0])
            if os.path.basename(source_dir).startswith(".archive_staging_"):
                return os.path.dirname(source_dir) or source_dir
            return source_dir
        return self.get_automatic_output_series_dir(
            self._txt_md_default_dir(),
            anchor_path=page_paths[0] if page_paths else "",
        )

    def _emit_archive_finalization_progress(
        self,
        *,
        message: str,
        total_images: int,
        page_index: int | None = None,
        image_name: str = "",
        detail: str = "",
    ) -> None:
        payload = {
            "phase": "pipeline",
            "service": "batch",
            "status": "running",
            "step_key": "finalizing_archive",
            "stage_name": "finalizing_archive",
            "message": message,
            "page_total": total_images,
            "page_index": max(min(int(page_index or 0), max(total_images - 1, 0)), 0) if total_images else None,
            "image_name": image_name,
            "panel_state": "running",
        }
        if detail:
            payload["detail"] = detail
        self.report_runtime_progress(payload)

    def _build_single_archive_output(
        self,
        page_paths: list[str],
        *,
        progress_callback: Callable[[dict], None] | None = None,
        export_settings: dict[str, object] | None = None,
    ) -> dict[str, object]:
        export_settings = (
            dict(export_settings)
            if export_settings is not None
            else self.get_resolved_export_settings()
        )
        archive_items: list[tuple[str, str]] = []
        archive_source_paths: list[str] = []
        source_staging_dirs: set[str] = set()
        for file_path in page_paths or []:
            source_path = ComicTranslate._archive_source_for_page(self, file_path)
            if source_path:
                archive_items.append((file_path, source_path))
                archive_source_paths.append(source_path)
                parent_dir = os.path.basename(os.path.dirname(source_path))
                if parent_dir.startswith(".archive_staging_"):
                    source_staging_dirs.add(os.path.dirname(source_path))

        if not archive_items:
            return {
                "archive_path": "",
                "archive_root": "",
                "summary_updates": {},
                "preserved_preview": "",
            }

        fallback_dir = ComicTranslate._fallback_archive_output_dir(self, page_paths, archive_source_paths)
        compression_level = int(
            export_settings.get("resolved_automatic_output_archive_compression_level", 6)
        )
        archive_format = str(
            export_settings.get("resolved_automatic_output_archive_format", "cbz") or "cbz"
        )
        archive_path, archive_root = resolve_forced_archive_output_path(
            page_paths,
            fallback_dir=fallback_dir,
            fallback_bundle_name=self._txt_md_bundle_name(),
            archive_format=archive_format,
            archive_info=getattr(getattr(self, "file_handler", None), "archive_info", None),
            source_records=getattr(self, "export_source_by_path", {}),
            project_file=getattr(self, "project_file", None),
            temp_dir=getattr(self, "temp_dir", None),
        )
        archive_path = reserve_unique_path(archive_path)
        os.makedirs(archive_root, exist_ok=True)
        final_staging_dir = tempfile.mkdtemp(prefix="ct_archive_finalize_", dir=getattr(self, "temp_dir", None) or None)
        archive_page_format = str(
            export_settings.get("resolved_automatic_output_archive_image_format", "png") or "png"
        )

        preview_path = self._last_runtime_preview_path
        preserved_preview = ""
        try:
            preview_abs = os.path.abspath(preview_path) if preview_path else ""
            if preview_abs and any(
                os.path.commonpath([preview_abs, os.path.abspath(stage_dir)]) == os.path.abspath(stage_dir)
                for stage_dir in source_staging_dirs
            ):
                preserved_preview = preserve_preview_file(preview_path, temp_root=self.temp_dir)
        except Exception:
            preserved_preview = ""

        try:
            total_pages = len(archive_items)
            if progress_callback:
                progress_callback({
                    "message": "최종 아카이브 준비 중...",
                    "page_total": total_pages,
                    "page_index": max(total_pages - 1, 0),
                    "image_name": os.path.basename(archive_path),
                })
            for index, (file_path, source_path) in enumerate(archive_items):
                page_base_name = os.path.splitext(os.path.basename(file_path))[0]
                if progress_callback:
                    progress_callback({
                        "message": f"최종 아카이브 페이지 준비 중... ({index + 1}/{total_pages})",
                        "page_total": total_pages,
                        "page_index": index,
                        "image_name": os.path.basename(file_path),
                    })
                staged_page_path = os.path.join(
                    final_staging_dir,
                    build_archive_page_file_name(
                        index,
                        total_pages,
                        page_base_name,
                        archive_page_format,
                    ),
                )
                ComicTranslate._write_archive_stage_page(
                    self,
                    source_path=source_path,
                    output_path=staged_page_path,
                    export_settings=export_settings,
                )

            if progress_callback:
                progress_callback({
                    "message": "최종 아카이브 압축 중...",
                    "page_total": total_pages,
                    "page_index": max(total_pages - 1, 0),
                    "image_name": os.path.basename(archive_path),
                    "detail": archive_path,
                })
            make_archive(
                final_staging_dir,
                output_path=archive_path,
                compresslevel=compression_level,
            )
        finally:
            shutil.rmtree(final_staging_dir, ignore_errors=True)

        summary_updates: dict[str, dict[str, str]] = {}
        for file_path in page_paths or []:
            previous_page_output = ""
            existing_state = self.image_states.get(file_path, {})
            if isinstance(existing_state, dict):
                existing_summary = existing_state.get("processing_summary", {})
                if isinstance(existing_summary, dict):
                    previous_page_output = str(
                        existing_summary.get("translated_page_image_path")
                        or existing_summary.get("translated_image_path")
                        or ""
                    ).strip()
            if previous_page_output and os.path.splitext(previous_page_output)[1].lower() in {".zip", ".cbz", ".pdf"}:
                previous_page_output = ""
            summary_updates[file_path] = {
                "translated_image_path": archive_path,
                "translated_page_image_path": previous_page_output,
                "export_root": archive_root,
            }

        for stage_dir in source_staging_dirs:
            shutil.rmtree(stage_dir, ignore_errors=True)
        if progress_callback:
            progress_callback({
                "message": "최종 아카이브 생성 완료.",
                "page_total": len(archive_items),
                "page_index": max(len(archive_items) - 1, 0),
                "image_name": os.path.basename(archive_path),
                "detail": archive_path,
            })
        return {
            "archive_path": archive_path,
            "archive_root": archive_root,
            "summary_updates": summary_updates,
            "preserved_preview": preserved_preview,
        }

    def _apply_single_archive_output_result(self, result: dict[str, object]) -> str:
        archive_path = str(result.get("archive_path", "") or "")
        if not archive_path:
            return ""
        summary_updates = result.get("summary_updates", {})
        if isinstance(summary_updates, dict):
            for file_path, patch in summary_updates.items():
                if isinstance(file_path, str) and isinstance(patch, dict):
                    self.image_ctrl.update_processing_summary(file_path, patch)
        preserved_preview = str(result.get("preserved_preview", "") or "")
        if preserved_preview:
            self._last_runtime_preview_path = preserved_preview
        return archive_path

    def _finalize_single_archive_output(self, page_paths: list[str]) -> str:
        result = ComicTranslate._build_single_archive_output(self, page_paths)
        return ComicTranslate._apply_single_archive_output_result(self, result)

    def _complete_batch_callback(self, callback_token: object | None) -> bool:
        active_token = getattr(self, "_active_batch_callback_token", None)
        if callback_token is not None and active_token is not callback_token:
            return False
        if callback_token is None and active_token is not None:
            return False
        stage_processor = getattr(self, "_active_stage_run_processor", None)
        stage_token = getattr(self, "_active_stage_run_token", None)
        self._active_batch_callback_token = None
        self._active_batch_operation_callback = None
        self._active_stage_run_processor = None
        self._active_stage_run_token = None
        self._active_stage_export_settings = None
        self._batch_archive_finalizing = False
        self._batch_active = False
        self._batch_cancel_requested = False
        self._batch_pause_requested = False
        self._batch_failed = False
        try:
            if stage_processor is not None and stage_token is not None:
                stage_processor.release_execution_reservation(stage_token)
        finally:
            refresh = getattr(getattr(self, "batch_report_ctrl", None), "refresh_action_buttons", None)
            if callable(refresh):
                refresh()
        return True

    def _on_batch_task_discarded(self, callback_token: object) -> None:
        if getattr(self, "_active_batch_callback_token", None) is not callback_token:
            return
        was_paused = bool(
            getattr(self, "_batch_pause_requested", False)
            and not getattr(self, "_batch_cancel_requested", False)
        )
        self._batch_cancel_requested = not was_paused
        self._batch_failed = False
        self._last_batch_failure_detail = ""
        self.on_batch_process_finished(callback_token, discarded=True)

    def _on_batch_worker_error(self, callback_token: object, error_tuple) -> None:
        if getattr(self, "_active_batch_callback_token", None) is callback_token:
            ComicTranslate._invalidate_runtime_page_follow(self)
            self.default_error_handler(error_tuple)

    def _start_batch_process_for_paths(self, selected_paths: list[str], run_type: str = "batch") -> bool:
        if not selected_paths:
            return False

        selected_paths = [path for path in selected_paths if path in self.image_files]
        if not selected_paths:
            return False
        if bool(getattr(self, "_batch_active", False)):
            return False

        ComicTranslate._invalidate_runtime_page_follow(self)
        callback_token = object()
        self._active_batch_callback_token = callback_token
        self._batch_active = True
        self._batch_archive_finalizing = False
        execution_settings = None
        stage_processor = None
        run_lock_token = None
        report_started = False
        try:
            settings_page = getattr(self, "settings_page", None)
            if (
                not self.webtoon_mode
                and settings_page is not None
                and settings_page.get_workflow_mode() == STAGE_BATCHED_WORKFLOW_MODE
            ):
                stage_processor = getattr(self.pipeline, "stage_batched_processor", None)
                reserve = getattr(stage_processor, "reserve_execution_settings", None)
                if not callable(reserve):
                    raise RuntimeError(
                        QCoreApplication.translate(
                            "StageBatchedProcessor",
                            "The Stage-Batched run could not start with the captured settings.",
                        )
                    )
                execution_settings, run_lock_token = reserve(list(selected_paths))
                self._active_stage_run_processor = stage_processor
                self._active_stage_run_token = run_lock_token

            self._last_batch_request_paths = list(selected_paths)
            self._last_batch_run_type = run_type
            self._batch_failed = False
            self._batch_pause_requested = False
            self._last_batch_failure_detail = ""
            reset_output_reservations = getattr(self, "reset_automatic_output_reservations", None)
            if callable(reset_output_reservations):
                reset_output_reservations()
            # 사전 검사로 실행을 막지 않는다. 페이지 상태만 준비하고 바로 파이프라인으로 넘긴다.
            for path in selected_paths:
                self.image_ctrl.ensure_page_state(path)

            prepare_preview_run = getattr(self, "_prepare_intermediate_preview_run", None)
            if callable(prepare_preview_run):
                prepare_preview_run(run_type)
            else:
                self._intermediate_preview_disabled_notices = set()
            self.image_ctrl.clear_page_skip_errors_for_paths(selected_paths)
            self.selected_batch = selected_paths
            self._current_batch_run_type = run_type
            report_started = True
            self._start_batch_report(selected_paths, run_type=run_type)
            prepare_debug_artifact_run(
                self,
                selected_paths,
                run_type=run_type,
            )

            if self.manual_radio.isChecked():
                self.automatic_radio.setChecked(True)
                self.batch_mode_selected()
            self._batch_cancel_requested = False
            self._set_project_navigation_enabled(False)
            self.set_runtime_editing_locked(True)
            self.translate_button.setEnabled(False)
            self.cancel_button.setEnabled(True)
            self.save_as_project_button.setEnabled(False)
            self.webtoon_toggle.setEnabled(False)
            self.progress_bar.setVisible(True)
            self.batch_report_ctrl.refresh_action_buttons()
            self._show_automatic_progress_dialog(selected_paths, run_type)
            self.pipeline_status_panel.set_series_queue_pause_visible(
                run_type == "series_queue",
                pause_requested=False,
            )

            self._active_stage_export_settings = (
                dict(execution_settings.export_settings)
                if execution_settings is not None
                else None
            )
            if self.webtoon_mode:
                process = lambda: self.pipeline.webtoon_batch_process(selected_paths)
            else:
                if execution_settings is None:
                    process = lambda: self.pipeline.batch_process(selected_paths)
                else:
                    process = lambda: self.pipeline.batch_process(
                        selected_paths,
                        execution_settings=execution_settings,
                        run_lock_token=run_lock_token,
                    )
            self._active_batch_operation_callback = process
            self.run_threaded(
                process,
                None,
                lambda error: self._on_batch_worker_error(callback_token, error),
                lambda: self.on_batch_process_finished(callback_token),
                _discarded_callback=lambda: self._on_batch_task_discarded(
                    callback_token
                ),
                )
        except Exception as exc:
            if getattr(self, "_active_batch_callback_token", None) is callback_token:
                if report_started:
                    self._batch_failed = True
                    self._batch_cancel_requested = False
                    self._batch_pause_requested = False
                    self._last_batch_failure_detail = str(exc)
                    try:
                        self.on_batch_process_finished(
                            callback_token,
                            discarded=True,
                            setup_error=exc,
                        )
                    except Exception:
                        logger.exception("Failed to settle a batch that could not start.")
                if getattr(self, "_active_batch_callback_token", None) is callback_token:
                    self._set_project_navigation_enabled(True)
                    self.set_runtime_editing_locked(False)
                    self.progress_bar.setVisible(False)
                    self.translate_button.setEnabled(True)
                    self.cancel_button.setEnabled(True)
                    self.save_as_project_button.setEnabled(True)
                    self.webtoon_toggle.setEnabled(True)
                    self.selected_batch = []
                    self._current_batch_run_type = None
                    self._complete_batch_callback(callback_token)
            raise
        return True

    def _confirm_and_apply_auto_languages(self, selected_paths: list[str], run_type: str) -> bool:
        selected_paths = [path for path in selected_paths if path in self.image_files]
        if not selected_paths:
            return False

        source_lang = self.s_combo.currentText()
        target_lang = self.t_combo.currentText()
        ocr_mode = self.settings_page.get_tool_selection("ocr")
        source_lang_english = self.lang_mapping.get(source_lang, source_lang)
        resolved_ocr = resolve_ocr_engine(ocr_mode, source_lang_english)
        resolved_ocr_label = (
            resolved_ocr if normalize_ocr_mode(ocr_mode) == OCR_MODE_BEST_LOCAL else None
        )
        run_label = (
            self.tr("One-Page Auto")
            if run_type == "one_page_auto"
            else self.tr("Translate All")
        )
        confirmed = Messages.confirm_automatic_run(
            self,
            run_label=run_label,
            page_count=len(selected_paths),
            source_lang=source_lang,
            target_lang=target_lang,
            ocr_mode_label=self.settings_page.get_ocr_mode_label(ocr_mode),
            resolved_ocr_label=resolved_ocr_label,
        )
        if not confirmed:
            return False

        self.image_ctrl.apply_languages_to_paths(selected_paths, source_lang, target_lang)
        return True

    def start_batch_process(self):
        try:
            if self._memlogger is not None:
                self._memlogger.emit("batch_start_all")
        except Exception:
            pass
        if not self._confirm_and_apply_auto_languages(self.image_files, "batch"):
            return
        self._start_batch_process_for_paths(self.image_files, run_type="batch")

    def batch_translate_selected(self, selected_paths: list[str]):
        try:
            if self._memlogger is not None:
                self._memlogger.emit("batch_start_selected")
        except Exception:
            pass
        selected_paths = [p for p in selected_paths if p in self.image_files]
        self._start_batch_process_for_paths(selected_paths, run_type="batch")

    def retry_failed_batch_pages(self):
        if self._batch_active:
            return

        retry_paths = self.batch_report_ctrl.get_latest_retry_paths()
        if not retry_paths:
            Messages.show_info(
                self,
                self.tr("No failed pages from the latest batch are available to retry."),
                duration=5,
                closable=True,
                source="batch",
            )
            return

        self._start_batch_process_for_paths(retry_paths, run_type="retry_failed")

    def start_one_page_auto_process(self):
        if self._batch_active:
            return
        if not (0 <= self.curr_img_idx < len(self.image_files)):
            Messages.show_info(
                self,
                self.tr("No current page is available for automatic processing."),
                duration=5,
                closable=True,
                source="batch",
            )
            return
        current_path = self.image_files[self.curr_img_idx]
        if not self._confirm_and_apply_auto_languages([current_path], "one_page_auto"):
            return
        self._start_batch_process_for_paths([current_path], run_type="one_page_auto")

    def _release_batch_model_caches(self) -> tuple[str, list[dict[str, str]]]:
        pipeline = getattr(self, "pipeline", None)
        if pipeline is None:
            return "not_applicable", []
        try:
            pipeline.release_model_caches(raise_on_failure=True)
        except Exception as exc:
            logger.warning("Batch model-cache cleanup failed.", exc_info=True)
            return "failed", [
                {
                    "step": "release_model_caches",
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:1024],
                }
            ]
        try:
            if self._memlogger is not None:
                self._memlogger.emit("model_caches_released")
        except Exception:
            logger.debug("Could not record model-cache cleanup in memlog.", exc_info=True)
        return "completed", []

    def _finish_batch_process_ui(
        self,
        *,
        was_cancelled: bool,
        failed: bool,
        total_images: int,
        completed_batch_paths: list[str],
        report=None,
        archive_path: str = "",
        was_paused: bool = False,
        processing_status: str | None = None,
        archive_status: str = "not_applicable",
        processing_error: dict[str, object] | None = None,
        export_settings: dict[str, object] | None = None,
        skip_model_cache_release: bool = False,
    ) -> None:
        if skip_model_cache_release:
            application_cleanup_status, application_cleanup_errors = (
                "not_applicable",
                [],
            )
        else:
            application_cleanup_status, application_cleanup_errors = (
                self._release_batch_model_caches()
            )
        if processing_status is None:
            processing_status = (
                "cancelled"
                if was_cancelled
                else "paused"
                if was_paused
                else "failed"
                if failed
                else "completed"
            )
        auto_export_reason_code = (
            "run_cancelled"
            if was_cancelled
            else "run_paused"
            if was_paused
            else "run_failed"
            if failed
            else self.batch_report_ctrl.auto_export_ineligibility_reason(
                processing_status=processing_status,
                application_cleanup_status=application_cleanup_status,
                archive_status=archive_status,
            )
        )
        auto_export_kwargs = {
            "attempt": auto_export_reason_code is None,
            "reason_code": auto_export_reason_code,
        }
        if export_settings is not None:
            auto_export_kwargs["export_settings"] = export_settings
        auto_export_result = self._run_txt_md_auto_exports(
            completed_batch_paths,
            **auto_export_kwargs,
        )
        report = self._finalize_batch_report(
            was_cancelled,
            processing_status=processing_status,
            processing_error=processing_error,
            application_cleanup_status=application_cleanup_status,
            application_cleanup_errors=application_cleanup_errors,
            archive_status=archive_status,
            auto_export_result=auto_export_result,
        )
        terminal_status = str((report or {}).get("terminal_status", "incomplete"))
        failed = failed or terminal_status in {"failed", "cleanup_failed"}
        queue_failed = failed or terminal_status in {"report_failed", "incomplete"}
        if queue_failed:
            ComicTranslate._invalidate_runtime_page_follow(self)
        retry_allowed = bool(
            report
            and (report.get("processing_status") == "failed" or report.get("run_failed_count", 0))
            and report.get("report_status") == "completed"
            and report.get("cleanup_status") == "completed"
            and report.get("archive_status") in {"completed", "not_applicable"}
        )
        report_failed = terminal_status == "report_failed"
        incomplete = terminal_status == "incomplete"
        review_required = terminal_status == "review_required"
        cleanup_failed = terminal_status == "cleanup_failed"
        self._last_batch_output_root = self._find_latest_batch_output_root(completed_batch_paths)
        if archive_path:
            self._last_batch_output_root = os.path.dirname(archive_path)
        self.set_runtime_editing_locked(False)
        self._set_project_navigation_enabled(True)
        self.progress_bar.setVisible(False)
        self.translate_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.save_as_project_button.setEnabled(True)
        self.webtoon_toggle.setEnabled(True)
        self.selected_batch = []

        panel = self.pipeline_status_panel
        panel.set_series_queue_pause_visible(False, pause_requested=False)
        panel.set_output_root(self._last_batch_output_root)
        has_retry_paths = bool(self.batch_report_ctrl.get_latest_retry_paths())
        if was_cancelled:
            self.set_pipeline_overlay_active(True)
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "cancelled",
                "step_key": "done",
                "message": self.tr("작업이 취소되었습니다."),
                "panel_state": "cancelled",
            })
            notify_pipeline_event(
                {
                    "event_type": "pipeline_cancelled",
                    "run_type": self._last_batch_run_type,
                    "image_count": total_images,
                    "source_language": self.s_combo.currentText(),
                    "target_language": self.t_combo.currentText(),
                    "output_root": self._last_batch_output_root,
                }
            )
        elif was_paused:
            self.set_pipeline_overlay_active(True)
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "paused",
                "step_key": "paused",
                "message": self.tr("일시정지되었습니다. 시리즈 대기열에서 재개할 수 있습니다."),
                "panel_state": "paused",
            })
        elif cleanup_failed:
            self.set_pipeline_overlay_active(True)
            panel.show()
            panel.raise_()
            cleanup_detail = "; ".join(
                ": ".join(
                    str(value)
                    for value in (item.get("step"), item.get("error_type"), item.get("reason_code"))
                    if value
                )
                for item in (report or {}).get("cleanup_errors", [])
            )
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "failed",
                "step_key": "batch_cleanup",
                "message": QtCore.QCoreApplication.translate(
                    "BatchReportController", "Cleanup failed"
                ),
                "detail": cleanup_detail,
                "panel_state": "failed",
                "retry_available": has_retry_paths,
                "panel_message_level": "warning",
            })
        elif failed:
            self.set_pipeline_overlay_active(True)
            panel.show()
            panel.raise_()
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "failed",
                "step_key": "batch_failed",
                "message": QtCore.QCoreApplication.translate(
                    "BatchReportController", "Failed"
                ),
                "detail": self._last_batch_failure_detail,
                "panel_state": "failed",
                "retry_available": has_retry_paths,
                "panel_message_level": "error",
            })
            notify_pipeline_event(
                {
                    "event_type": "pipeline_failed",
                    "run_type": self._last_batch_run_type,
                    "image_count": total_images,
                    "source_language": self.s_combo.currentText(),
                    "target_language": self.t_combo.currentText(),
                    "output_root": self._last_batch_output_root,
                    "detail": self._last_batch_failure_detail,
                }
            )
        elif report_failed:
            self.set_pipeline_overlay_active(True)
            panel.show()
            panel.raise_()
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "failed",
                "step_key": "run_report",
                "message": QtCore.QCoreApplication.translate(
                    "BatchReportController",
                    "The run finished, but its report could not be saved. Outputs are preserved.",
                ),
                "panel_state": "failed",
                "retry_available": has_retry_paths,
                "panel_message_level": "warning",
            })
        elif incomplete:
            self.set_pipeline_overlay_active(True)
            panel.show()
            panel.raise_()
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "failed",
                "step_key": "incomplete_report",
                "message": QtCore.QCoreApplication.translate(
                    "BatchReportController",
                    "The run finished, but some results or cleanup remain unverified. Outputs are preserved.",
                ),
                "panel_state": "failed",
                "retry_available": has_retry_paths,
                "panel_message_level": "warning",
            })
        elif review_required:
            self.set_pipeline_overlay_active(True)
            panel.show()
            panel.raise_()
            panel.update_event({
                "phase": "done",
                "service": "batch",
                "status": "review_required",
                "step_key": "review_required",
                "message": QtCore.QCoreApplication.translate("BatchReportController", "Review required"),
                "panel_state": "done",
                "panel_message_level": "warning",
            })
        else:
            self.set_pipeline_overlay_active(True)
            self._automatic_progress_tracker.record_batch_completion(success=True, total_images=total_images)
            self.on_runtime_progress_update({
                "phase": "done",
                "service": "batch",
                "status": "completed",
                "step_key": "done",
                "message": self.tr("자동번역이 완료되었습니다."),
                "page_total": total_images,
                "page_index": max(total_images - 1, 0),
                "image_name": "",
                "preview_path": self._last_runtime_preview_path,
                "panel_state": "done",
                "panel_message_level": "success",
                "auto_hide_ms": 5000,
            })
            self._play_completion_sound_if_enabled()
            # Reserved hook for future ntfy integration. Keep best-effort and non-blocking.
            notify_pipeline_event(
                {
                    "event_type": "pipeline_completed",
                    "run_type": self._last_batch_run_type,
                    "success": True,
                    "image_count": total_images,
                    "source_language": self.s_combo.currentText(),
                    "target_language": self.t_combo.currentText(),
                    "output_root": self._last_batch_output_root,
                }
            )

        self._cleanup_intermediate_preview_run(keep_failed=bool(queue_failed and not was_cancelled and not was_paused))
        if report and report["skipped_count"] > 0 and not was_paused:
            Messages.show_batch_skipped_summary(self, report["skipped_count"])
        elif not was_cancelled and not failed and not was_paused:
            if not report_failed and not incomplete and not review_required:
                Messages.show_translation_complete(self)
        self.batch_report_ctrl.refresh_action_buttons()
        finish_debug_artifact_run(
            self,
            status=(
                "cancelled"
                if was_cancelled
                else "paused"
                if was_paused
                else "failed"
                if queue_failed
                else "completed"
            ),
        )
        try:
            self.series_ctrl.on_batch_process_finished(
                was_cancelled=was_cancelled,
                failed=queue_failed,
                was_paused=was_paused,
                retry_allowed=retry_allowed,
            )
        except Exception:
            logger.debug("Series queue completion hook failed.", exc_info=True)

    def _start_batch_archive_finalization(
        self,
        *,
        completed_batch_paths: list[str],
        total_images: int,
        processing_status: str,
        export_settings: dict[str, object] | None = None,
        callback_token: object | None = None,
    ) -> None:
        self._batch_archive_finalizing = True
        self.cancel_button.setEnabled(False)
        self._emit_archive_finalization_progress(
            message=self.tr("페이지 처리가 완료되었습니다. 최종 아카이브 생성 중..."),
            total_images=total_images,
            page_index=max(total_images - 1, 0),
        )

        archive_result: dict[str, object] = {}
        archive_failed = {
            "value": False,
            "detail": "",
            "error_type": "",
            "report_message": "",
        }
        terminal = {"value": False}

        def is_current_callback() -> bool:
            active_token = getattr(self, "_active_batch_callback_token", None)
            return (
                active_token is None
                if callback_token is None
                else active_token is callback_token
            )

        def progress_callback(event: dict) -> None:
            if terminal["value"] or not is_current_callback():
                return
            self._emit_archive_finalization_progress(
                message=str(event.get("message") or "최종 아카이브 생성 중..."),
                total_images=int(event.get("page_total") or total_images),
                page_index=event.get("page_index"),
                image_name=str(event.get("image_name") or ""),
                detail=str(event.get("detail") or ""),
            )

        def worker() -> dict[str, object]:
            if export_settings is None:
                return ComicTranslate._build_single_archive_output(
                    self,
                    completed_batch_paths,
                    progress_callback=progress_callback,
                )
            return ComicTranslate._build_single_archive_output(
                self,
                completed_batch_paths,
                progress_callback=progress_callback,
                export_settings=export_settings,
            )

        def on_result(result: dict[str, object]) -> None:
            if not terminal["value"] and is_current_callback() and isinstance(result, dict):
                archive_result.update(result)

        def on_error(error_tuple) -> None:
            if terminal["value"] or not is_current_callback():
                return
            ComicTranslate._invalidate_runtime_page_follow(self)
            archive_failed["value"] = True
            try:
                exctype, value, traceback_str = error_tuple
                archive_failed["detail"] = f"{exctype.__name__}: {value}"
                archive_failed["error_type"] = exctype.__name__
                archive_failed["report_message"] = archive_failed["detail"]
                logger.error("Failed to finalize automatic archive output.\n%s", traceback_str)
            except Exception:
                archive_failed["detail"] = str(error_tuple)
                archive_failed["error_type"] = "ArchiveFinalizationError"
                archive_failed["report_message"] = archive_failed["detail"]
                logger.exception("Failed to finalize automatic archive output.")

        def on_finished() -> None:
            if terminal["value"] or not is_current_callback():
                return
            terminal["value"] = True
            failed = bool(archive_failed["value"])
            archive_path = ""
            if not failed:
                try:
                    archive_path = ComicTranslate._apply_single_archive_output_result(self, archive_result)
                except Exception as exc:
                    logger.exception("Failed to apply automatic archive output result.")
                    failed = True
                    archive_failed["detail"] = self.tr("Failed to apply automatic archive output result.")
                    archive_failed["error_type"] = type(exc).__name__
                    archive_failed["report_message"] = (
                        f"{type(exc).__name__}: {str(exc)}"[:1024]
                    )
            if failed:
                self._batch_failed = True
                self._last_batch_failure_detail = archive_failed["detail"]
                self.on_runtime_progress_update({
                    "phase": "error",
                    "service": "batch",
                    "status": "failed",
                    "step_key": "finalizing_archive",
                    "message": self.tr("최종 아카이브 생성에 실패했습니다."),
                    "detail": archive_failed["detail"],
                    "page_total": total_images,
                    "page_index": max(total_images - 1, 0),
                    "panel_state": "failed",
                })
            finish_kwargs = {
                "was_cancelled": False,
                "failed": failed,
                "total_images": total_images,
                "completed_batch_paths": completed_batch_paths,
                "archive_path": archive_path,
                "processing_status": processing_status,
                "archive_status": "failed" if failed else "completed",
            }
            if failed:
                finish_kwargs["processing_error"] = {
                    "error_type": archive_failed["error_type"] or "ArchiveFinalizationError",
                    "phase": "archive_finalization",
                    "message": archive_failed["report_message"] or archive_failed["detail"][:1024],
                }
            if export_settings is not None:
                finish_kwargs["export_settings"] = export_settings
            try:
                self._finish_batch_process_ui(**finish_kwargs)
            finally:
                ComicTranslate._complete_batch_callback(self, callback_token)

        try:
            self.run_threaded_immediate(worker, on_result, on_error, on_finished)
        except Exception as exc:
            on_error((type(exc), exc, traceback.format_exc()))
            on_finished()

    def on_batch_process_finished(
        self,
        callback_token: object | None = None,
        *,
        discarded: bool = False,
        setup_error: BaseException | None = None,
    ):
        active_token = getattr(self, "_active_batch_callback_token", None)
        if callback_token is None and active_token is not None:
            return
        if callback_token is not None and active_token is not callback_token:
            return
        self._active_batch_operation_callback = None
        was_paused = self._batch_pause_requested and not self._batch_cancel_requested
        was_cancelled = self._batch_cancel_requested and not was_paused
        failed = bool(self._batch_failed or setup_error is not None)
        keep_path = None
        if (
            callback_token is not None
            and self.selected_batch
            and not (was_paused or was_cancelled or failed or discarded)
            and not getattr(self, "_is_shutting_down", False)
        ):
            # 정상 완료 때 이미 접수한 마지막 페이지 로드는 마저 표시한다.
            keep_path = self.selected_batch[-1]
        ComicTranslate._invalidate_runtime_page_follow(self, keep_path=keep_path)
        try:
            if self._memlogger is not None:
                self._memlogger.emit("batch_finished")
        except Exception:
            pass
        if setup_error is not None:
            was_cancelled = False
            was_paused = False
        total_images = len(self.selected_batch)
        completed_batch_paths = (
            []
            if discarded or setup_error is not None
            else list(self.selected_batch)
        )
        stage_export_settings = getattr(self, "_active_stage_export_settings", None)
        export_settings = (
            dict(stage_export_settings)
            if stage_export_settings is not None
            else None
        )
        self._active_stage_export_settings = None
        self._batch_cancel_requested = False
        self._batch_pause_requested = False
        self._batch_failed = False
        self._current_batch_run_type = None
        setup_processing_error = (
            {
                "error_type": type(setup_error).__name__,
                "phase": "batch_start",
                "message": str(setup_error)[:1024],
            }
            if setup_error is not None
            else None
        )
        if getattr(self, "_is_shutting_down", False):
            release_caches = getattr(self, "_release_batch_model_caches", None)
            cleanup_status, cleanup_errors = (
                ("not_applicable", [])
                if discarded or setup_error is not None
                else (
                    release_caches()
                    if callable(release_caches)
                    else ("not_observed", [])
                )
            )
            auto_export_kwargs = {
                "attempt": False,
                "reason_code": "shutdown",
            }
            if export_settings is not None:
                auto_export_kwargs["export_settings"] = export_settings
            auto_export_result = self._run_txt_md_auto_exports(
                completed_batch_paths,
                **auto_export_kwargs,
            )
            self._finalize_batch_report(
                False,
                processing_status="interrupted",
                application_cleanup_status=cleanup_status,
                application_cleanup_errors=cleanup_errors,
                archive_status="not_applicable",
                auto_export_result=auto_export_result,
            )
            finish_debug_artifact_run(self, status="interrupted")
            self.selected_batch = []
            ComicTranslate._complete_batch_callback(self, callback_token)
            return
        processing_status = (
            "cancelled"
            if was_cancelled
            else "paused"
            if was_paused
            else "failed"
            if failed
            else "completed"
        )
        archive_status = "not_applicable"
        try:
            archive_requested = (
                not was_cancelled
                and not was_paused
                and not failed
                and is_single_archive_mode(
                    export_settings
                    if export_settings is not None
                    else self.get_resolved_export_settings()
                )
            )
        except Exception:
            logger.warning("Could not resolve automatic archive cleanup status.", exc_info=True)
            archive_requested = False
            archive_status = "not_observed"
        if archive_requested:
            finalize_kwargs = {
                "completed_batch_paths": completed_batch_paths,
                "total_images": total_images,
                "processing_status": processing_status,
            }
            if callback_token is not None:
                finalize_kwargs["callback_token"] = callback_token
            if export_settings is not None:
                finalize_kwargs["export_settings"] = export_settings
            try:
                self._start_batch_archive_finalization(**finalize_kwargs)
            except Exception as exc:
                logger.exception("Could not start automatic archive finalization.")
                try:
                    self._finish_batch_process_ui(
                        was_cancelled=False,
                        failed=True,
                        total_images=total_images,
                        completed_batch_paths=completed_batch_paths,
                        was_paused=False,
                        processing_status="failed",
                        archive_status="failed",
                        processing_error={
                            "error_type": type(exc).__name__,
                            "phase": "archive_start",
                            "message": str(exc)[:1024],
                        },
                        skip_model_cache_release=discarded,
                        **(
                            {"export_settings": export_settings}
                            if export_settings is not None
                            else {}
                        ),
                    )
                finally:
                    ComicTranslate._complete_batch_callback(self, callback_token)
            return

        finish_kwargs = {
            "was_cancelled": was_cancelled,
            "failed": failed,
            "total_images": total_images,
            "completed_batch_paths": completed_batch_paths,
            "was_paused": was_paused,
            "processing_status": processing_status,
            "archive_status": archive_status,
        }
        if setup_processing_error is not None:
            finish_kwargs["processing_error"] = setup_processing_error
        if discarded or setup_error is not None:
            finish_kwargs["skip_model_cache_release"] = True
        if export_settings is not None:
            finish_kwargs["export_settings"] = export_settings
        try:
            self._finish_batch_process_ui(**finish_kwargs)
        finally:
            ComicTranslate._complete_batch_callback(self, callback_token)

    def _find_latest_batch_output_root(self, page_paths: list[str]) -> str:
        for file_path in reversed(list(page_paths or [])):
            state = self.image_states.get(file_path, {})
            summary = state.get("processing_summary", {}) if isinstance(state, dict) else {}
            export_root = str(summary.get("export_root", "")).strip()
            if export_root:
                return export_root
        return ""

    def _open_latest_batch_output(self) -> None:
        output_root = self._last_batch_output_root or self._find_latest_batch_output_root(self._last_batch_request_paths)
        if not output_root:
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(output_root))

    def _play_completion_sound_if_enabled(self) -> None:
        settings = self.settings_page.get_notification_settings()
        if not bool(settings.get("enable_completion_sound", True)):
            return
        play_completion_sound(
            str(settings.get("completion_sound_mode") or SYSTEM_SOUND_MODE),
            str(settings.get("completion_sound_file") or ""),
        )

    def disable_hbutton_group(self):
        for button in self.hbutton_group.get_button_group().buttons():
            button.setEnabled(False)

    def enable_hbutton_group(self):
        for button in self.hbutton_group.get_button_group().buttons():
            button.setEnabled(True)

    def block_detect(self, load_rects: bool = True):
        self.manual_workflow_ctrl.block_detect(load_rects)

    def finish_ocr_translate(self, single_block=False):
        self.manual_workflow_ctrl.finish_ocr_translate(single_block)

    def ocr(self, single_block=False):
        self.manual_workflow_ctrl.ocr(single_block)

    def translate_image(self, single_block=False):
        self.manual_workflow_ctrl.translate_image(single_block)

    def _get_visible_text_items(self):
        return self.manual_workflow_ctrl._get_visible_text_items()

    def update_translated_text_items(self, single_blk: bool):
        self.manual_workflow_ctrl.update_translated_text_items(single_blk)

    def inpaint_and_set(self):
        self.manual_workflow_ctrl.inpaint_and_set()

    def blk_detect_segment(self, result): 
        self.manual_workflow_ctrl.blk_detect_segment(result)

    def load_segmentation_points(self):
        self.manual_workflow_ctrl.load_segmentation_points()
                
    def _on_segmentation_bboxes_ready(self, results):
        self.manual_workflow_ctrl._on_segmentation_bboxes_ready(results)

    def update_progress(self, index: int, total_images: int, step: int, total_steps: int, change_name: bool):
        if self._batch_cancel_requested:
            return

        # Assign weights to image processing and archiving (adjust as needed)
        image_processing_weight = 0.9
        archiving_weight = 0.1

        archive_info_list = self.file_handler.archive_info
        total_archives = len(archive_info_list)
        image_list = self.selected_batch if self.selected_batch else self.image_files

        if change_name:
            if index < total_images:
                im_path = image_list[index]
                im_name = os.path.basename(im_path)
                self.progress_bar.setFormat(QCoreApplication.translate('Messages', 'Processing:') + f" {im_name} . . . %p%")
            else:
                archive_index = index - total_images
                self.progress_bar.setFormat(QCoreApplication.translate('Messages', 'Archiving:') + f" {archive_index + 1}/{total_archives} . . . %p%")

        if index < total_images:
            # Image processing progress
            task_progress = (index / total_images) * image_processing_weight
            step_progress = (step / total_steps) * (1 / total_images) * image_processing_weight
        else:
            # Archiving progress
            archive_index = index - total_images
            task_progress = image_processing_weight + (archive_index / total_archives) * archiving_weight
            step_progress = (step / total_steps) * (1 / total_archives) * archiving_weight

        progress = (task_progress + step_progress) * 100 
        self.progress_bar.setValue(int(progress))

    def on_download_event(self, status: str, name: str):
        """Show a loading-type MMessage while models/files are being downloaded."""
        # Keep a counter of active downloads to handle multiple files
        if not hasattr(self, "_active_downloads"):
            self._active_downloads = 0

        if status == 'start':
            self._active_downloads += 1
            filename = os.path.basename(name)
            self.set_download_status(self.tr(f"Downloading model file: {filename}"))
        elif status == 'end':
            self._active_downloads = max(0, self._active_downloads - 1)
            if self._active_downloads == 0:
                self.set_download_status(None)
                # Do not change the main window loading spinner here; it's managed by the running task lifecycle

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Left:
            self.image_ctrl.navigate_images(-1)
        elif event.key() == QtCore.Qt.Key_Right:
            self.image_ctrl.navigate_images(1)
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        try:
            self.text_ctrl._commit_pending_text_command()
        except Exception:
            pass
        if not getattr(self, "_skip_close_prompt", False):
            has_glossary_draft = self._has_project_glossary_draft()
            if has_glossary_draft and not self._confirm_project_glossary_draft_discard():
                event.ignore()
                return
            if self.has_unsaved_changes():
                msg_box = QtWidgets.QMessageBox(self)
                msg_box.setIcon(QtWidgets.QMessageBox.Question)
                msg_box.setWindowTitle(self.tr("Unsaved Changes"))
                message = self.tr("Save changes to this file?")
                msg_box.setText(message)
                save_btn = msg_box.addButton(self.tr("Save"), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
                msg_box.addButton(self.tr("Don't Save"), QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
                cancel_btn = msg_box.addButton(self.tr("Cancel"), QtWidgets.QMessageBox.ButtonRole.RejectRole)
                msg_box.setDefaultButton(save_btn)
                msg_box.exec()
                clicked = msg_box.clickedButton()

                if clicked == save_btn:
                    self.project_ctrl.thread_save_project(
                        post_save_callback=self._finish_close_after_save
                    )
                    event.ignore()
                    return
                if clicked == cancel_btn or clicked is None:
                    event.ignore()
                    return
        else:
            self._skip_close_prompt = False

        self.project_ctrl.shutdown_autosave(clear_recovery=True)
        self.shutdown()

        # Save all settings when the application is closed
        self.settings_page.save_settings()
        self.project_ctrl.save_main_page_settings()
        self.image_ctrl.cleanup()
        
        # Delete temp archive folders
        for archive in self.file_handler.archive_info:
            temp_dir = archive['temp_dir']
            if os.path.exists(temp_dir): 
                shutil.rmtree(temp_dir)  

        for root, dirs, files in os.walk(self.temp_dir, topdown=False):
            for name in files:
                os.remove(os.path.join(root, name))
            for name in dirs:
                os.rmdir(os.path.join(root, name))
        os.rmdir(self.temp_dir)

        super().closeEvent(event)

    def shutdown(self):
        if getattr(self, "_is_shutting_down", False):
            return
        self._is_shutting_down = True
        self._batch_cancel_requested = True
        self._batch_pause_requested = False

        self.batch_report_ctrl.shutdown()

        try:
            self.cancel_current_task()
        except Exception:
            pass

        try:
            self.threadpool.clear()
            self.threadpool.waitForDone(2000)
        except Exception:
            pass

        try:
            self.clear_undo_stacks()
        except Exception:
            pass

        try:
            self.settings_page.shutdown()
        except Exception:
            pass
        try:
            self.pipeline_status_panel.hide()
            self.set_pipeline_overlay_active(False)
            self.open_workspace_overlay.hide()
        except Exception:
            pass
        router_shutdown_error = None
        router_coordinator = getattr(self, "local_llama_router_coordinator", None)
        if isinstance(router_coordinator, LocalLlamaRouterCoordinator):
            try:
                router_coordinator.stop(
                    service="app_shutdown",
                    allow_foreign_owner_teardown=True,
                )
            except Exception as exc:
                router_shutdown_error = exc
                logger.exception("Router terminal cleanup failed during application shutdown.")
        try:
            ocr_runtime_manager = self.local_ocr_runtime_manager
            if isinstance(ocr_runtime_manager, LocalOCRRuntimeManager):
                ocr_runtime_manager.shutdown(allow_foreign_owner_teardown=True)
            else:
                ocr_runtime_manager.shutdown()
        except Exception:
            logger.exception("OCR runtime cleanup failed during application shutdown.")
        try:
            translation_runtime_manager = self.local_translation_runtime_manager
            if isinstance(translation_runtime_manager, LocalGemmaRuntimeManager):
                translation_runtime_manager.shutdown(
                    allow_foreign_owner_teardown=True,
                )
            else:
                translation_runtime_manager.shutdown()
        except Exception:
            logger.exception("Gemma runtime cleanup failed during application shutdown.")
        if router_shutdown_error is not None:
            self._last_runtime_shutdown_error = str(router_shutdown_error)
        try:
            translation_memory_store = getattr(
                self,
                "translation_memory_store",
                None,
            )
            if translation_memory_store is not None:
                translation_memory_store.close()
        except Exception:
            pass
        try:
            ocr_cache = getattr(self, "paddleocr_persistent_result_cache", None)
            if ocr_cache is not None:
                ocr_cache.close()
        except Exception:
            pass
