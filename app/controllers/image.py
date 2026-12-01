from __future__ import annotations

import os
import imkit as imk
import numpy as np
from typing import TYPE_CHECKING, List
from datetime import datetime
from PySide6 import QtCore

from app.ui.dayu_widgets.message import MMessage
from app.ui.messages import Messages
from app.ui.commands.image import SetImageCommand, ToggleSkipImagesCommand
from app.ui.commands.inpaint import PatchInsertCommand
from app.ui.commands.inpaint import PatchCommandBase
from app.ui.commands.box import AddTextItemCommand
from app.ui.canvas.rectangle import MoveableRectItem
from app.ui.canvas.text_item import TextBlockItem
from app.controllers.psd_importer import ImportedPsdPage, import_psd_files, prepare_psd_font_catalog
from app.controllers.psd_support import ensure_photoshopapi_available
from app.controllers.open_workspace import OpenWorkspaceCoordinator, PreparedWorkspace
from app.ui.list_view import PageListItemData
from app.ui.list_view_image_loader import ListViewImageLoader
from app.thread_worker import GenericWorker
from app.path_materialization import ensure_path_materialized
from app.projects.project_types import (
    PROJECT_KIND_SINGLE,
    has_project_file_extension,
)
from modules.utils.archives import natural_sort_key
from modules.utils.export_paths import normalize_export_source_record
from modules.utils.automatic_output import default_project_output_preferences
from modules.utils.textblock import ensure_text_block_id
from modules.utils.file_handler import get_prepared_path_source
from modules.utils.inpaint_strokes import (
    PATCH_KIND_INPAINT,
    PATCH_KIND_RESTORE,
    STROKE_ROLE_ADD,
    normalize_patch_kind,
)

if TYPE_CHECKING:
    from controller import ComicTranslate


class ImageStateController:
    def __init__(self, main: ComicTranslate):
        self.main = main
        self._nav_request_id = 0
        self._nav_worker: GenericWorker | None = None
        self._runtime_nav_target: tuple[int, str] | None = None
        self._page_skip_errors: dict[str, dict] = {}
        self._active_page_error_message: MMessage | None = None
        self._active_page_error_path: str | None = None
        self._suppress_dismiss_message_ids: set[int] = set()
        self._active_transient_skip_message: MMessage | None = None
        
        # Initialize lazy image loader for list view
        self.page_list_loader = ListViewImageLoader(
            self.main.page_list.content_view(),
            avatar_size=(35, 50)
        )
        self.page_list_loader.set_model(self.main.page_list.model())
        initial_size = self.main.page_list.thumbnail_size()
        self.page_list_loader.set_avatar_size(initial_size.width(), initial_size.height())
        self.main.page_list.thumbnail_size_changed.connect(self.page_list_loader.set_avatar_size)

    def ensure_page_state(self, file_path: str) -> dict:
        state = self.main.image_states.setdefault(file_path, {})
        state.setdefault('viewer_state', {})
        state.setdefault('source_lang', self.main.s_combo.currentText())
        state.setdefault('target_lang', self.main.t_combo.currentText())
        state.setdefault('brush_strokes', [])
        state.setdefault('blk_list', [])
        state.setdefault('skip', False)
        state.setdefault('render_dirty', False)
        state.setdefault('last_render_signature', "")
        state.setdefault('last_rendered_at', "")
        return state

    def apply_languages_to_paths(
        self,
        paths: list[str],
        source_lang: str,
        target_lang: str,
    ) -> None:
        for file_path in paths or []:
            state = self.ensure_page_state(file_path)
            state["source_lang"] = source_lang
            state["target_lang"] = target_lang

    def _resolve_page_sort_source(self, file_path: str) -> tuple[str, str]:
        source_records = getattr(self.main, "export_source_by_path", {}) or {}
        source_record = normalize_export_source_record(source_records.get(file_path))
        if source_record is not None:
            return source_record["source_path"], source_record["kind"]

        lazy_source = get_prepared_path_source(file_path)
        archive_path = str((lazy_source or {}).get("archive_path", "")).strip()
        if archive_path:
            return os.path.abspath(archive_path), "archive"

        return os.path.abspath(file_path), "file"

    def _safe_mtime(self, path: str) -> float:
        if not path:
            return 0.0
        try:
            return float(os.path.getmtime(path))
        except Exception:
            return 0.0

    def _build_page_list_items(self) -> list[PageListItemData]:
        items: list[PageListItemData] = []
        for file_path in self.main.image_files:
            source_path, source_kind = self._resolve_page_sort_source(file_path)
            items.append(
                PageListItemData(
                    file_path=file_path,
                    file_name=os.path.basename(file_path),
                    display_name=os.path.basename(file_path),
                    skipped=bool(self.main.image_states.get(file_path, {}).get("skip", False)),
                    modified_at=self._safe_mtime(source_path or file_path),
                    source_path=source_path,
                    source_kind=source_kind,
                )
            )
        return items

    def _restore_page_selection(self, selected_paths: list[str], current_file: str | None) -> None:
        if selected_paths:
            self.main.page_list.set_selected_paths(selected_paths, current_file)
        elif current_file in self.main.image_files:
            self.main.page_list.setCurrentRow(self.main.image_files.index(current_file))
        elif self.main.image_files:
            self.main.page_list.setCurrentRow(0)

    def _apply_image_order(self, new_order: list[str], *, clear_active_sort: bool = False) -> None:
        if not new_order or new_order == self.main.image_files:
            return

        current_file = self._current_file_path()
        selected_paths = self.main.page_list.selected_file_paths()
        if current_file:
            self.save_current_image_state()

        self.invalidate_pending_nav_loads()
        self.main.image_files = list(new_order)

        if current_file in self.main.image_files:
            self.main.curr_img_idx = self.main.image_files.index(current_file)
        elif self.main.image_files:
            self.main.curr_img_idx = 0
        else:
            self.main.curr_img_idx = -1

        if self.main.webtoon_mode and hasattr(self.main.image_viewer, "webtoon_manager"):
            manager = self.main.image_viewer.webtoon_manager
            try:
                manager.scene_item_manager.save_all_scene_items_to_states()
            except Exception:
                pass
            manager.load_images_lazy(self.main.image_files, max(0, self.main.curr_img_idx))

        self.main.page_list.blockSignals(True)
        if clear_active_sort:
            self.main.page_list.clear_active_sort()
        self.update_image_cards()
        self._restore_page_selection(selected_paths, current_file)
        if 0 <= self.main.curr_img_idx < len(self.main.image_files):
            current_path = self.main.image_files[self.main.curr_img_idx]
            if current_path in self.main.undo_stacks:
                self.main.undo_group.setActiveStack(self.main.undo_stacks[current_path])
            self.page_list_loader.force_load_image(self.main.curr_img_idx)
        self.main.page_list.blockSignals(False)
        self.main.mark_all_render_dirty()
        self.main.mark_project_dirty()

    def _default_export_group_name(self, file_path: str) -> str:
        state = self.main.image_states.get(file_path, {})
        group_name = str(state.get("export_group_name", "")).strip()
        if group_name:
            return group_name
        project_ctrl = getattr(self.main, "project_ctrl", None)
        if project_ctrl is not None:
            try:
                bundle_name = str(project_ctrl._get_export_bundle_name() or "").strip()
                if bundle_name:
                    return bundle_name
            except Exception:
                pass
        return os.path.splitext(os.path.basename(file_path))[0] or "chapter"

    def _build_image_state(
        self,
        file_path: str,
        viewer_state: dict,
        brush_strokes: list,
        blk_list: list,
        skip_status: bool,
        existing_state: dict | None = None,
    ) -> dict:
        state = dict(existing_state or self.main.image_states.get(file_path, {}) or {})
        state.update(
            {
                "viewer_state": viewer_state,
                "source_lang": self.main.s_combo.currentText(),
                "target_lang": self.main.t_combo.currentText(),
                "brush_strokes": brush_strokes,
                "blk_list": blk_list,
                "skip": bool(skip_status),
                "export_group_name": str(
                    state.get("export_group_name") or self._default_export_group_name(file_path)
                ).strip(),
            }
        )
        return state

    def reset_processing_summary(self, file_path: str, run_type: str = "manual") -> dict:
        state = self.ensure_page_state(file_path)
        summary = {
            "last_run_timestamp": datetime.now().isoformat(timespec="seconds"),
            "run_type": run_type,
            "source_lang": state.get("source_lang", self.main.s_combo.currentText()),
            "target_lang": state.get("target_lang", self.main.t_combo.currentText()),
            "stage_status": {},
            "last_failure_reason": "",
        }
        state["processing_summary"] = summary
        return summary

    def _deep_merge_dict(self, target: dict, patch: dict) -> dict:
        for key, value in (patch or {}).items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                self._deep_merge_dict(target[key], value)
            else:
                target[key] = value
        return target

    def update_processing_summary(self, file_path: str, patch: dict | None = None, **kwargs) -> dict:
        state = self.ensure_page_state(file_path)
        summary = state.get("processing_summary")
        if not isinstance(summary, dict):
            summary = self.reset_processing_summary(file_path, run_type="manual")
        merged_patch = {}
        if patch:
            merged_patch.update(patch)
        if kwargs:
            merged_patch.update(kwargs)
        self._deep_merge_dict(summary, merged_patch)
        summary["last_run_timestamp"] = datetime.now().isoformat(timespec="seconds")
        state["processing_summary"] = summary
        translated_output = str(summary.get("translated_image_path", "") or "").strip()
        if translated_output and "translated_image_path" in merged_patch:
            state["render_dirty"] = False
            state["last_rendered_at"] = datetime.now().isoformat(timespec="seconds")
            state["last_render_output_path"] = translated_output
            try:
                self.main.refresh_render_dirty_ui()
            except Exception:
                pass
        return summary

    def mark_processing_stage(
        self,
        file_path: str,
        stage: str,
        status: str,
        reason: str = "",
        **extra,
    ) -> dict:
        summary = self.update_processing_summary(file_path)
        stage_status = summary.setdefault("stage_status", {})
        payload = {
            "status": status,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        if reason:
            payload["reason"] = reason
            if status == "failed":
                summary["last_failure_reason"] = reason
        if extra:
            payload.update(extra)
        stage_status[stage] = payload
        summary["stage_status"] = stage_status
        return self.update_processing_summary(file_path, {"stage_status": stage_status})

    def _is_content_flagged_error(self, error: str) -> bool:
        lowered = (error or "").lower()
        return (
            "flagged as unsafe" in lowered
            or "content was flagged" in lowered
            or "safety filters" in lowered
        )

    def _resolve_skip_message_type(self, skip_reason: str, error: str) -> str:
        if self._is_content_flagged_error(error):
            return MMessage.ErrorType
        if skip_reason == "Text Blocks":
            return MMessage.InfoType
        return MMessage.WarningType

    def _summarize_skip_error(self, error: str) -> str:
        if not error:
            return ""
        # If the error is a short, custom message (like a translation), return it fully
        # instead of stripping everything after the first newline.
        if "Traceback" not in error and len(error) < 500:
            return error.strip()

        for raw_line in error.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.lower().startswith("traceback"):
                break
            if line.startswith('File "') or line.startswith("File '"):
                continue
            if line.startswith("During handling of the above exception"):
                continue
            return line
        return ""

    def _build_skip_message(self, image_path: str, skip_reason: str, error: str) -> str:
        file_name = os.path.basename(image_path)
        reason = self._summarize_skip_error(error)
        invalid_translation_response = reason == "Invalid translation response"
        if invalid_translation_response:
            reason = QtCore.QCoreApplication.translate(
                "Messages",
                "Invalid translation response",
            )
        t = QtCore.QCoreApplication.translate

        message_map = {
            "Text Blocks": t("Messages", "No Text Blocks Detected.\nSkipping:"),
            "OCR": t("Messages", "Could not recognize detected text.\nSkipping:"),
            "inpaint": QtCore.QCoreApplication.translate(
                "Messages",
                "Could not inpaint detected text.\nSkipping:",
            ),
            "Inpaint": QtCore.QCoreApplication.translate(
                "Messages",
                "Could not inpaint detected text.\nSkipping:",
            ),
            "Translator": t("Messages", "Could not get translations.\nSkipping:"),
            "translation": QtCore.QCoreApplication.translate(
                "BatchReportController",
                "Translation failed",
            ),
            "OCR Chunk Failed": t("Messages", "Could not recognize webtoon chunk.\nSkipping:"),
            "Translation": t("Messages", "Could not translate webtoon chunk.\nSkipping:"),
            "Translation Chunk Failed": t("Messages", "Could not translate webtoon chunk.\nSkipping:"),
        }

        base = message_map.get(
            skip_reason,
            t("Messages", "Page processing failed.\nSkipping:")
        )
        text = f"{base} {file_name}"
        if reason:
            text += f"\n{reason}"
        if invalid_translation_response:
            text += "\n" + QtCore.QCoreApplication.translate(
                "Messages",
                "Try another translator",
            )
        return text

    def _close_transient_skip_notice(self):
        msg = self._active_transient_skip_message
        if msg is None:
            return
        try:
            msg.close()
        except Exception:
            pass
        self._active_transient_skip_message = None

    def _show_transient_skip_notice(self, text: str, dayu_type: str):
        self._close_transient_skip_notice()
        show_func = {
            MMessage.InfoType: MMessage.info,
            MMessage.WarningType: MMessage.warning,
            MMessage.ErrorType: MMessage.error,
        }.get(dayu_type, MMessage.warning)
        self._active_transient_skip_message = show_func(
            text=text,
            parent=self.main,
            duration=6,
            closable=True,
        )

    def _hide_active_page_skip_error(self):
        msg = self._active_page_error_message
        if msg is None:
            self._active_page_error_path = None
            return
        self._suppress_dismiss_message_ids.add(id(msg))
        try:
            msg.close()
        except Exception:
            pass
        self._active_page_error_message = None
        self._active_page_error_path = None

    def _on_page_error_closed(self, file_path: str, message: MMessage):
        msg_id = id(message)
        if msg_id in self._suppress_dismiss_message_ids:
            self._suppress_dismiss_message_ids.discard(msg_id)
        else:
            state = self._page_skip_errors.get(file_path)
            if state:
                state["dismissed"] = True
        if self._active_page_error_message is message:
            self._active_page_error_message = None
            self._active_page_error_path = None

    def _show_page_skip_error_for_file(self, file_path: str):
        state = self._page_skip_errors.get(file_path)
        if not state or state.get("dismissed"):
            return
        if (
            self._active_page_error_path == file_path
            and self._active_page_error_message is not None
            and self._active_page_error_message.isVisible()
        ):
            return

        self._hide_active_page_skip_error()
        show_func = {
            MMessage.InfoType: MMessage.info,
            MMessage.WarningType: MMessage.warning,
            MMessage.ErrorType: MMessage.error,
        }.get(state.get("dayu_type"), MMessage.warning)
        message = show_func(
            text=state.get("text", ""),
            parent=self.main,
            duration=None,
            closable=True,
        )
        message.sig_closed.connect(
            lambda fp=file_path, msg=message: self._on_page_error_closed(fp, msg)
        )
        self._active_page_error_message = message
        self._active_page_error_path = file_path

    def handle_webtoon_page_focus(self, file_path: str, explicit_navigation: bool):
        """Apply page-skip popup policy for webtoon navigation.

        explicit_navigation=True means deliberate jump (page list/report),
        False means passive scroll-driven page change.
        """
        if explicit_navigation:
            self._show_page_skip_error_for_file(file_path)
        else:
            self._hide_active_page_skip_error()

    def _clear_page_skip_error(self, file_path: str):
        self._page_skip_errors.pop(file_path, None)
        if self._active_page_error_path == file_path:
            self._hide_active_page_skip_error()

    def clear_page_skip_errors_for_paths(self, file_paths: List[str]):
        for file_path in file_paths:
            self._clear_page_skip_error(file_path)

    def _current_file_path(self) -> str | None:
        if 0 <= self.main.curr_img_idx < len(self.main.image_files):
            return self.main.image_files[self.main.curr_img_idx]
        return None

    def load_initial_image(self, file_paths: List[str]):
        pdf_import_format = self.main.settings_page.get_pdf_import_format()
        file_paths = self.main.file_handler.prepare_files(
            file_paths,
            import_format=pdf_import_format,
        )
        self.main.image_files = file_paths

        if file_paths:
            return self.load_image(file_paths[0])
        return None

    def load_image(self, file_path: str) -> np.ndarray:
        if file_path in self.main.image_data and self.main.image_data[file_path] is not None:
            return self.main.image_data[file_path]

        # Check if the image has been displayed before
        if file_path in self.main.image_history:
            # Get the current index from the history
            current_index = self.main.current_history_index[file_path]
            
            # Get the temp file path at the current index
            current_temp_path = self.main.image_history[file_path][current_index]
            ensure_path_materialized(current_temp_path)
            
            # Load the image from the temp file
            rgb_image = imk.read_image(current_temp_path)
            
            if rgb_image is not None:
                return rgb_image

        # If not in memory and not in history (or failed to load from temp),
        # load from the original file path
        ensure_path_materialized(file_path)
        rgb_image = imk.read_image(file_path)
        return rgb_image

    def invalidate_pending_nav_loads(self):
        """Ignore stale async navigation results after page/state mutations."""
        self._nav_request_id += 1
        self._nav_worker = None
        self._runtime_nav_target = None

    def invalidate_runtime_nav_load(self):
        if self._runtime_nav_target is not None:
            self.invalidate_pending_nav_loads()

    def _evict_loaded_image(self, file_path: str):
        self.main.image_data.pop(file_path, None)
        self.main.in_memory_history[file_path] = []
        self.main.in_memory_patches.pop(file_path, None)

    def sync_loaded_image_cache(self, preferred_file_path: str | None = None):
        """Keep loaded_images aligned with image_data entries that are really in memory."""
        valid_paths = set(self.main.image_files)
        materialized_paths = {
            path
            for path, image in self.main.image_data.items()
            if path in valid_paths and image is not None
        }

        ordered: list[str] = []
        seen: set[str] = set()

        def _append(path: str):
            if path in materialized_paths and path not in seen:
                ordered.append(path)
                seen.add(path)

        for path in self.main.loaded_images:
            _append(path)

        for path in self.main.image_files:
            if path == preferred_file_path:
                continue
            _append(path)

        if preferred_file_path is not None and preferred_file_path in materialized_paths:
            if preferred_file_path in seen:
                ordered = [path for path in ordered if path != preferred_file_path]
                seen.discard(preferred_file_path)
            ordered.append(preferred_file_path)
            seen.add(preferred_file_path)

        max_images = max(1, int(getattr(self.main, "max_images_in_memory", 1) or 1))
        while len(ordered) > max_images:
            self._evict_loaded_image(ordered.pop(0))

        self.main.loaded_images = ordered

    def register_loaded_image(self, file_path: str):
        """Mark a page as resident in memory and evict older cached pages."""
        self.sync_loaded_image_cache()
        if self.main.image_data.get(file_path) is None:
            return

        if file_path in self.main.loaded_images:
            self.main.loaded_images.remove(file_path)
        self.main.loaded_images.append(file_path)

        max_images = max(1, int(getattr(self.main, "max_images_in_memory", 1) or 1))
        while len(self.main.loaded_images) > max_images:
            oldest_image = self.main.loaded_images.pop(0)
            self._evict_loaded_image(oldest_image)


    def clear_state(self):
        self.invalidate_pending_nav_loads()
        # Clear existing image data
        self.main.setWindowTitle("Project1.ctpr[*]")
        self._close_transient_skip_notice()
        self._hide_active_page_skip_error()
        self._page_skip_errors.clear()
        self._suppress_dismiss_message_ids.clear()
        self.main.image_files = []
        self.main.export_source_by_path = {}
        self.main.image_states.clear()
        self.main.image_data.clear()
        self.main.image_history.clear()
        self.main.current_history_index.clear()
        self.main.blk_list = []
        self.main.displayed_images.clear()
        self.main.image_viewer.clear_rectangles(page_switch=True)
        self.main.image_viewer.clear_brush_strokes(page_switch=True)
        self.main.s_text_edit.clear()
        self.main.t_text_edit.clear()
        self.main.image_viewer.clear_text_items()
        self.main.loaded_images = []
        self.main.in_memory_history.clear()
        self.main.clear_undo_stacks()
        self.main.image_patches.clear()
        self.main.in_memory_patches.clear()
        self.main.project_file = None
        self.main.project_kind = PROJECT_KIND_SINGLE
        self.main.project_glossary = []
        self.main.project_tool_selections = None
        set_project_glossary = getattr(
            self.main.settings_page,
            "set_project_glossary_settings",
            None,
        )
        if callable(set_project_glossary):
            set_project_glossary([])
        enable_project_glossary = getattr(
            self.main.settings_page,
            "set_project_glossary_editor_enabled",
            None,
        )
        if callable(enable_project_glossary):
            enable_project_glossary(True)
        set_project_tool_selections = getattr(
            self.main.settings_page,
            "set_project_tool_selections",
            None,
        )
        if callable(set_project_tool_selections):
            set_project_tool_selections(None)
        enable_project_tool_selection = getattr(
            self.main.settings_page,
            "set_project_tool_selection_editor_enabled",
            None,
        )
        if callable(enable_project_tool_selection):
            enable_project_tool_selection(False)
        self.main.project_output_preferences = default_project_output_preferences()
        self.main.clear_automatic_output_metric_cache()
        try:
            self.main.batch_report_ctrl.clear_latest_report()
        except Exception:
            pass
        self.main.image_cards.clear()
        self.main.current_card = None
        self.main.page_list.blockSignals(True)
        self.main.page_list.clear()
        self.main.page_list.clear_active_sort()
        self.main.page_list.blockSignals(False)
        self.page_list_loader.clear()
        self.main.refresh_automatic_output_controls()

        # Reset current_image_index
        self.main.curr_img_idx = -1
        self.main.set_project_clean()
        try:
            self.main.batch_report_ctrl.refresh_action_buttons()
        except Exception:
            pass

    def thread_load_images(self, paths: List[str]):
        normalized_paths = [
            os.path.normpath(os.path.abspath(path))
            for path in (paths or [])
            if isinstance(path, str) and path
        ]
        if normalized_paths and any(has_project_file_extension(path) for path in normalized_paths):
            if len(normalized_paths) == 1 and has_project_file_extension(normalized_paths[0]):
                self.main._open_project_by_type(normalized_paths[0])
                return
            self.main.default_error_handler(
                (
                    ValueError,
                    ValueError(
                        "Project files cannot be opened together with other imported files."
                    ),
                    "",
                )
            )
            return

        psd_paths = [p for p in normalized_paths if p.lower().endswith(".psd")]
        if psd_paths:
            if len(psd_paths) != len(normalized_paths):
                self.main.default_error_handler(
                    (
                        ValueError,
                        ValueError(
                            "PSD import does not support mixing PSD files with other file types in one load request."
                        ),
                        "",
                    )
                )
                return
            if not ensure_photoshopapi_available(self.main):
                return
            try:
                prepare_psd_font_catalog()
            except Exception:
                pass
            coordinator = self.main.open_workspace_ctrl

            def prepare_psd(report_progress):
                report_progress(
                    {
                        "stage": "decode",
                        "message": self.main.tr("Importing PSD files..."),
                        "current": 0,
                        "total": len(psd_paths),
                    }
                )
                return self._import_psd_files(psd_paths)

            def commit_psd(pages):
                self.main.project_ctrl.clear_recovery_checkpoint()
                self.clear_state()
                self.on_psd_imported(pages)

            coordinator.run(
                message=self.main.tr("Importing PSD files..."),
                prepare=prepare_psd,
                commit=commit_psd,
            )
            return

        coordinator = self.main.open_workspace_ctrl
        pdf_import_format = self.main.settings_page.get_pdf_import_format()

        def prepare(report_progress):
            return OpenWorkspaceCoordinator.prepare_regular_files(
                report_progress,
                self.main,
                normalized_paths,
                pdf_import_format,
            )

        def commit(prepared: PreparedWorkspace) -> bool:
            prepared.defer_success(self.main.project_ctrl.clear_recovery_checkpoint)
            self.clear_state()
            self.main.file_handler = prepared.file_handler
            self.main.image_files = list(prepared.file_paths)
            self._apply_prepared_workspace_incrementally(
                prepared,
                coordinator=coordinator,
            )
            return False

        coordinator.run(
            message=self.main.tr("Checking selected files..."),
            prepare=prepare,
            commit=commit,
        )

    def _apply_prepared_workspace_incrementally(
        self,
        prepared: PreparedWorkspace,
        *,
        coordinator: OpenWorkspaceCoordinator,
    ) -> None:
        files = list(prepared.file_paths)
        first_image = prepared.first_image
        if files and first_image is not None:
            first_path = files[0]
            self.main.image_data[first_path] = first_image
            self.main.image_history[first_path] = [first_path]
            self.main.in_memory_history[first_path] = [first_image.copy()]
            self.main.current_history_index[first_path] = 0

        cursor = 0

        def apply_chunk() -> None:
            nonlocal cursor
            timer = QtCore.QElapsedTimer()
            timer.start()
            try:
                while cursor < len(files) and timer.elapsed() < 8:
                    file_path = files[cursor]
                    self.save_image_state(file_path)
                    self.main.create_undo_stack_for_path(file_path)
                    cursor += 1
                coordinator.progress(
                    {
                        "stage": "page-list",
                        "message": self.main.tr("Building the page list..."),
                        "current": cursor,
                        "total": len(files),
                    }
                )
                if cursor < len(files):
                    QtCore.QTimer.singleShot(0, self.main, apply_chunk)
                    return

                if files:
                    self.main.page_list.blockSignals(True)
                    self.update_image_cards()
                    self.main.page_list.setCurrentRow(0)
                    self.main.page_list.blockSignals(False)
                    self.display_image_from_loaded(first_image, 0, switch_page=False)
                    self.register_loaded_image(files[0])
                    self.main.mark_project_dirty()
                else:
                    self.main.image_viewer.clear_scene()
                self.main.image_viewer.resetTransform()
                self.main.image_viewer.fitInView()
                self.main.batch_report_ctrl.refresh_action_buttons()
                if prepared.prepare_remaining is not None:
                    coordinator.first_ready()
                    self._show_pdf_import_warnings()

                    def on_remaining_ready(new_files):
                        prepared.prepare_remaining = None
                        files.extend(new_files)
                        self.main.image_files.extend(new_files)
                        QtCore.QTimer.singleShot(0, self.main, apply_chunk)

                    def on_remaining_error(error_tuple):
                        coordinator.fail(error_tuple)

                    def on_remaining_discarded():
                        if coordinator.active:
                            error = RuntimeError("PDF page preparation was interrupted.")
                            coordinator.fail((type(error), error, ""))

                    self.main.run_threaded(
                        prepared.prepare_remaining,
                        on_remaining_ready,
                        on_remaining_error,
                        _discarded_callback=on_remaining_discarded,
                    )
                    return
                self._show_pdf_import_warnings()
                coordinator.complete()
            except Exception as exc:
                import traceback

                coordinator.fail((type(exc), exc, traceback.format_exc()))

        QtCore.QTimer.singleShot(0, self.main, apply_chunk)

    def _import_psd_files(self, psd_paths: List[str]) -> list[ImportedPsdPage]:
        return import_psd_files(psd_paths)

    def on_psd_imported(self, pages: list[ImportedPsdPage]):
        if not pages:
            self.main.image_viewer.clear_scene()
            return

        warnings: list[str] = []

        for page in pages:
            file_path = page.image_path
            rgb_image = page.rgb_image
            if page.warning:
                warnings.append(f"{os.path.basename(page.source_path)}: {page.warning}")

            self.main.image_files.append(file_path)
            self.main.image_data[file_path] = rgb_image
            self.main.image_history[file_path] = [file_path]
            self.main.in_memory_history[file_path] = [rgb_image.copy()]
            self.main.current_history_index[file_path] = 0
            self.main.image_states[file_path] = self._build_image_state(
                file_path,
                page.viewer_state,
                [],
                [],
                False,
            )

            self.main.create_undo_stack_for_path(file_path)

        self.main.page_list.blockSignals(True)
        self.update_image_cards()
        self.main.page_list.setCurrentRow(0)
        self.main.page_list.blockSignals(False)
        self.highlight_card(0)

        self.display_image_from_loaded(self.main.image_data[self.main.image_files[0]], 0, switch_page=False)
        self.main.image_viewer.resetTransform()
        self.main.image_viewer.fitInView()
        self.main.mark_project_dirty()

        unique_warnings = list(dict.fromkeys(warnings))
        if unique_warnings:
            self._show_transient_skip_notice(unique_warnings[0], MMessage.WarningType)

    def thread_insert(self, paths: List[str]):
        if self.main.image_files:
            busy_dialog = Messages.show_busy(
                self.main,
                self.main.tr("Importing pages..."),
                title=self.main.tr("Import"),
                minimum_visible_ms=300,
            )

            def on_files_prepared(prepared_files):
                if not prepared_files:
                    return
                self.invalidate_pending_nav_loads()
                # Save current state and determine insert position
                self.save_current_image_state()
                
                # Insert at the end of the list
                insert_position = len(self.main.image_files)
                
                # Insert files into the main image_files list
                for i, file_path in enumerate(prepared_files):
                    self.main.image_files.insert(insert_position + i, file_path)
                    
                    # Initialize image state for new files
                    self.main.image_data[file_path] = None
                    self.main.image_history[file_path] = [file_path]
                    self.main.in_memory_history[file_path] = []
                    self.main.current_history_index[file_path] = 0
                    
                    # Initialize empty image state for new files
                    skip_status = False
                    self.main.image_states[file_path] = self._build_image_state(
                        file_path,
                        {},
                        [],
                        [],
                        skip_status,
                    )
                    
                    # Create undo stack for new file
                    self.main.create_undo_stack_for_path(file_path)

                self.main.page_list.clear_active_sort()
                
                # Handle webtoon mode specific updates
                if self.main.webtoon_mode:
                    # Use the insert_pages method for webtoon mode
                    success = self.main.image_viewer.webtoon_manager.insert_pages(prepared_files, insert_position)
                    
                    if success:
                        # Update image cards and set selection to the first inserted image
                        self.update_image_cards()
                        self.main.page_list.blockSignals(True)
                        self.main.page_list.setCurrentRow(insert_position)
                        self.main.page_list.blockSignals(False)
                        
                        # Update current index to the first inserted image
                        self.main.curr_img_idx = insert_position
                    else:
                        # Fallback to full reload if insert failed
                        current_page = max(0, self.main.curr_img_idx)
                        self.main.image_viewer.webtoon_manager.load_images_lazy(self.main.image_files, current_page)
                        self.update_image_cards()
                        self.main.page_list.blockSignals(True)
                        self.main.page_list.setCurrentRow(current_page)
                        self.main.page_list.blockSignals(False)
                else:
                    # Handle normal mode
                    self.update_image_cards()
                    self.main.page_list.setCurrentRow(insert_position)
                    
                    # Load and display the first inserted image
                    path = prepared_files[0]
                    new_index = self.main.image_files.index(path)
                    im = self.load_image(path)
                    self.display_image_from_loaded(im, new_index, False)
                self.main.mark_all_render_dirty()
                self.main.mark_project_dirty()
                self._show_pdf_import_warnings()

            def on_insert_error(error_tuple):
                Messages.close_busy(busy_dialog, force=True)
                self.main.default_error_handler(error_tuple)

            pdf_import_format = self.main.settings_page.get_pdf_import_format()
            self.main.run_threaded(
                lambda: self.main.file_handler.prepare_files(
                    paths,
                    True,
                    import_format=pdf_import_format,
                ),
                on_files_prepared,
                on_insert_error,
                lambda: Messages.close_busy(busy_dialog),
            )
        else:
            self.thread_load_images(paths)

    def on_initial_image_loaded(self, rgb_image: np.ndarray):
        if rgb_image is not None:
            self.main.image_data[self.main.image_files[0]] = rgb_image
            self.main.image_history[self.main.image_files[0]] = [self.main.image_files[0]]
            self.main.in_memory_history[self.main.image_files[0]] = [rgb_image.copy()]
            self.main.current_history_index[self.main.image_files[0]] = 0
            self.save_image_state(self.main.image_files[0])

        for file in self.main.image_files:
            self.save_image_state(file)
            self.main.create_undo_stack_for_path(file)

        if self.main.image_files:
            self.main.page_list.blockSignals(True)
            self.update_image_cards()
            self.main.page_list.setCurrentRow(0)
            self.main.page_list.blockSignals(False)
            self.display_image_from_loaded(self.main.image_data[self.main.image_files[0]], 0, switch_page=False)
            self.register_loaded_image(self.main.image_files[0])
        else:
            self.main.image_viewer.clear_scene()

        self.main.image_viewer.resetTransform()
        self.main.image_viewer.fitInView()
        if self.main.image_files:
            self.main.mark_project_dirty()
        try:
            self.main.batch_report_ctrl.refresh_action_buttons()
        except Exception:
            pass
        self._show_pdf_import_warnings()

    def _show_pdf_import_warnings(self) -> None:
        warnings = self.main.file_handler.consume_pdf_import_warnings()
        if not warnings:
            return
        page_numbers = ", ".join(str(item["page_number"]) for item in warnings)
        size_details = "; ".join(
            "{page_number}: {requested_width}×{requested_height} → "
            "{applied_width}×{applied_height}".format(**item)
            for item in warnings
        )
        message = QtCore.QCoreApplication.translate(
            "PdfImport",
            "PDF import limited {count} page(s) to protect memory. "
            "Pages: {pages}. Requested/applied sizes: {sizes}.",
        )
        message = (
            message.replace("{count}", str(len(warnings)))
            .replace("{pages}", page_numbers)
            .replace("{sizes}", size_details)
        )
        Messages.show_warning(
            self.main,
            message,
            duration=None,
            closable=True,
            source="pdf_import",
        )

    def update_image_cards(self):
        self.main.page_list.set_page_items(self._build_page_list_items())
        self.main.image_cards.clear()
        self.main.current_card = None
        self.page_list_loader.set_model(self.main.page_list.model())
        self.page_list_loader.set_file_paths(self.main.image_files)
        self.main.refresh_automatic_output_controls()

    def handle_image_reorder(self, ordered_items: list[str]):
        if not self.main.image_files:
            return
        new_order = [path for path in ordered_items if path in self.main.image_files]
        if len(new_order) != len(self.main.image_files):
            return
        self._apply_image_order(new_order, clear_active_sort=True)

    def sort_images(self, sort_key: str, direction: str) -> None:
        if len(self.main.image_files) < 2:
            return

        ordered_paths = list(self.main.image_files)
        current_order = {path: idx for idx, path in enumerate(ordered_paths)}
        metadata = {
            path: {
                "basename_key": natural_sort_key(os.path.basename(path)),
                "mtime": self._safe_mtime(self._resolve_page_sort_source(path)[0] or path),
                "current_order": current_order[path],
            }
            for path in ordered_paths
        }

        if sort_key == "name":
            ordered_paths.sort(key=lambda path: metadata[path]["current_order"])
            ordered_paths.sort(
                key=lambda path: metadata[path]["basename_key"],
                reverse=(direction == "desc"),
            )
        elif sort_key == "date":
            ordered_paths.sort(key=lambda path: metadata[path]["current_order"])
            ordered_paths.sort(key=lambda path: metadata[path]["basename_key"])
            ordered_paths.sort(
                key=lambda path: metadata[path]["mtime"],
                reverse=(direction == "desc"),
            )
        else:
            return

        self._apply_image_order(ordered_paths)

    def on_card_selected(self, current, previous):
        if current is None:
            self._hide_active_page_skip_error()
            return

        index = -1
        file_path = None
        if hasattr(current, "isValid"):
            if not current.isValid():
                self._hide_active_page_skip_error()
                return
            index = current.row()
            file_path = current.data(QtCore.Qt.ItemDataRole.UserRole)
        elif isinstance(current, int):
            index = current

        if not isinstance(file_path, str) or file_path not in self.main.image_files:
            if not (0 <= index < len(self.main.image_files)):
                self._hide_active_page_skip_error()
                return
            file_path = self.main.image_files[index]
        else:
            index = self.main.image_files.index(file_path)
        self.main.curr_tblock_item = None
        # Force load the selected image thumbnail
        self.page_list_loader.force_load_image(index)
        self._hide_active_page_skip_error()
        try:
            self.main.batch_report_ctrl.refresh_action_buttons()
        except Exception:
            pass

        # Avoid circular calls when in webtoon mode
        if getattr(self.main, '_processing_page_change', False):
            self._show_page_skip_error_for_file(file_path)
            return
        
        if self.main.webtoon_mode:
            # In webtoon mode, just scroll to the page using the unified image viewer
            if self.main.image_viewer.hasPhoto():
                print(f"Card selected: scrolling to page {index}")
                
                # Set the current index immediately to avoid confusion
                self.main.curr_img_idx = index
                
                # Scroll to the page (this will set _programmatic_scroll = True)
                self.main.image_viewer.scroll_to_page(index)
                # Note: highlighting is now handled by on_selection_changed
                
                # Load minimal page state without interfering with the webtoon view
                if file_path in self.main.image_states:
                    state = self.main.image_states[file_path]
                    # Only load language settings in webtoon mode
                    # Block signals to prevent triggering save when loading state
                    self.main.s_combo.blockSignals(True)
                    self.main.t_combo.blockSignals(True)
                    self.main.s_combo.setCurrentText(state.get('source_lang', ''))
                    self.main.t_combo.setCurrentText(state.get('target_lang', ''))
                    self.main.s_combo.blockSignals(False)
                    self.main.t_combo.blockSignals(False)
                    
                # Clear text edits
                self.main.text_ctrl.clear_text_edits()
            else:
                # Webtoon viewer not ready, fall back to regular mode
                self._run_async_nav_load(index)
        else:
            # Regular mode - load and display the image
            self._run_async_nav_load(index)

        self._show_page_skip_error_for_file(file_path)

    def navigate_images(self, direction: int):
        if self.main.image_files:
            new_index = self.main.curr_img_idx + direction
            if 0 <= new_index < len(self.main.image_files):
                self.main.page_list.setCurrentRow(new_index)

    def _run_async_nav_load(self, index: int, *, switch_page: bool = True):
        """Load a selected image asynchronously without entering the batch queue.

        This keeps page switching responsive while batch processing is ongoing.
        """
        if not (0 <= index < len(self.main.image_files)):
            return

        file_path = self.main.image_files[index]
        target = (index, file_path)
        if not switch_page:
            if self._nav_worker is not None and self._runtime_nav_target is None:
                return
            if index == self.main.curr_img_idx:
                self.invalidate_runtime_nav_load()
                return
            if target == self._runtime_nav_target:
                return

        self.invalidate_pending_nav_loads()
        req_id = self._nav_request_id
        if not switch_page:
            self._runtime_nav_target = target

        def _bg_load():
            img = self.load_image(file_path)
            # Preload inpaint patches into memory so that load_patch_state
            # doesn't hit disk on the main thread.
            if req_id == self._nav_request_id:
                self._preload_patches(file_path, request_id=req_id)
            return img

        worker = GenericWorker(_bg_load)

        def _finish_request():
            if req_id != self._nav_request_id:
                return False
            self._nav_worker = None
            self._runtime_nav_target = None
            return (
                not getattr(self.main, "_is_shutting_down", False)
                and (switch_page or not self.main.webtoon_mode)
                and index < len(self.main.image_files)
                and self.main.image_files[index] == file_path
            )

        def _select_displayed_row(index):
            page_list = self.main.page_list
            was_blocked = page_list.blockSignals(True)
            try:
                page_list.setCurrentRow(index)
            finally:
                page_list.blockSignals(was_blocked)
            self.highlight_card(index)

        def _on_result(result):
            if not _finish_request():
                return
            if result is None:
                if switch_page:
                    _select_displayed_row(self.main.curr_img_idx)
                return
            if not switch_page:
                cached = self.main.image_data.get(file_path)
                if cached is not None:
                    result = cached
            self.display_image_from_loaded(result, index, switch_page=switch_page)
            if not switch_page:
                _select_displayed_row(index)

        def _on_error(error):
            if _finish_request() and switch_page:
                _select_displayed_row(self.main.curr_img_idx)
                self.main.default_error_handler(error)

        worker.signals.result.connect(
            lambda result: QtCore.QTimer.singleShot(0, self.main, lambda: _on_result(result))
        )
        worker.signals.error.connect(
            lambda error: QtCore.QTimer.singleShot(0, self.main, lambda: _on_error(error))
        )
        self._nav_worker = worker
        try:
            self.main.threadpool.start(worker)
        except Exception:
            if _finish_request() and switch_page:
                _select_displayed_row(self.main.curr_img_idx)
            raise

    def _preload_patches(self, file_path: str, request_id: int | None = None):
        """Read patch images from disk into in_memory_patches on a worker thread.

        This prevents load_patch_state from blocking the main thread with
        synchronous disk reads when the user switches pages.
        """
        saved_patches = self.main.image_patches.get(file_path)
        if not saved_patches:
            return
        mem_list = self.main.in_memory_patches.get(file_path, [])
        mem_hashes = {m['hash'] for m in mem_list}
        loaded = []
        for saved in saved_patches:
            # Stop stale preload work when user already switched to another page.
            if request_id is not None and request_id != self._nav_request_id:
                return
            if saved['hash'] not in mem_hashes:
                ensure_path_materialized(saved['png_path'])
                rgb_img = imk.read_image(saved['png_path'])
                if rgb_img is not None:
                    loaded.append({
                        'bbox': saved['bbox'],
                        'image': rgb_img,
                        'hash': saved['hash'],
                        'kind': normalize_patch_kind(saved.get('kind', PATCH_KIND_INPAINT)),
                        'order': int(saved.get('order', 0) or 0),
                    })
        if loaded:
            self.main.in_memory_patches.setdefault(file_path, []).extend(loaded)

    def highlight_card(self, index: int):
        """Track the current page path for code that expects a selected page."""
        if 0 <= index < len(self.main.image_files):
            self.main.current_card = self.main.image_files[index]
        else:
            self.main.current_card = None

    def on_selection_changed(self, selected_indices: list):
        """Keep track of the most recent selected page path."""
        if selected_indices:
            current_index = selected_indices[-1]
            if 0 <= current_index < len(self.main.image_files):
                self.main.current_card = self.main.image_files[current_index]
        else:
            self.main.current_card = None

    def handle_image_deletion(self, file_paths: list[str]):
        """Handles the deletion of images based on the provided file paths."""

        self.invalidate_pending_nav_loads()
        self.save_current_image_state()
        removed_any = False
        
        # Delete the files first.
        for file_path in file_paths:
            if file_path in self.main.image_files:
                # Remove from the image_files list
                self.main.image_files.remove(file_path)
                removed_any = True
                self._clear_page_skip_error(file_path)
                
                # Remove associated data
                self.main.image_data.pop(file_path, None)
                self.main.image_history.pop(file_path, None)
                self.main.in_memory_history.pop(file_path, None)
                self.main.current_history_index.pop(file_path, None)
                self.main.image_states.pop(file_path, None)  
                self.main.image_patches.pop(file_path, None)  
                self.main.in_memory_patches.pop(file_path, None)  

                self.main.remove_undo_stack_for_path(file_path)
                    
                if file_path in self.main.displayed_images:
                    self.main.displayed_images.remove(file_path)
                    
                if file_path in self.main.loaded_images:
                    self.main.loaded_images.remove(file_path)

        # Handle webtoon mode specific updates
        if self.main.webtoon_mode:
            # Use non-destructive page removal in webtoon mode
            if self.main.image_files:
                self.main.page_list.clear_active_sort()
                # Get full file paths of deleted files from the webtoon manager's file paths
                webtoon_file_paths = self.main.image_viewer.webtoon_manager.image_loader.image_file_paths
                deleted_file_paths = []
                for file_path in file_paths:
                    matching_paths = [fp for fp in webtoon_file_paths if fp == file_path]
                    deleted_file_paths.extend(matching_paths)
                
                # Remove pages non-destructively from webtoon manager
                success = self.main.image_viewer.webtoon_manager.remove_pages(deleted_file_paths)
                
                if success:
                    # Adjust current index if necessary
                    if self.main.curr_img_idx >= len(self.main.image_files):
                        self.main.curr_img_idx = len(self.main.image_files) - 1
                    
                    current_page = max(0, self.main.curr_img_idx)
                    self.update_image_cards()
                    self.main.page_list.blockSignals(True)
                    self.main.page_list.setCurrentRow(current_page)
                    self.main.page_list.blockSignals(False)
                else:
                    # Fallback to full reload if non-destructive removal failed
                    current_page = max(0, self.main.curr_img_idx)
                    self.main.image_viewer.webtoon_manager.load_images_lazy(self.main.image_files, current_page)
                    self.update_image_cards()
                    self.main.page_list.blockSignals(True)
                    self.main.page_list.setCurrentRow(current_page)
                    self.main.page_list.blockSignals(False)
            else:
                # If no images remain, exit webtoon mode and reset to drag browser
                self.main.webtoon_mode = False
                self.main.image_viewer.webtoon_manager.clear()
                self.main.curr_img_idx = -1
                self.main.central_stack.setCurrentWidget(self.main.drag_browser)
                try:
                    self.main.show_home_screen()
                except Exception:
                    pass
                self.update_image_cards()
        else:
            # Handle normal mode
            if self.main.image_files:
                self.main.page_list.clear_active_sort()
                if self.main.curr_img_idx >= len(self.main.image_files):
                    self.main.curr_img_idx = len(self.main.image_files) - 1

                new_index = max(0, self.main.curr_img_idx - 1)
                file = self.main.image_files[new_index]
                im = self.load_image(file)
                self.display_image_from_loaded(im, new_index, False)
                self.update_image_cards()
                self.main.page_list.blockSignals(True)
                self.main.page_list.setCurrentRow(new_index)
                self.main.page_list.blockSignals(False)
            else:
                # If no images remain, reset the view to the drag browser.
                self.main.curr_img_idx = -1
                self.main.central_stack.setCurrentWidget(self.main.drag_browser)
                try:
                    self.main.show_home_screen()
                except Exception:
                    pass
                self.update_image_cards()

        # If the project has been emptied via deletion, drop stale crash recovery data.
        if not self.main.image_files:
            self.main.project_ctrl.clear_recovery_checkpoint()

        if removed_any:
            self.main.mark_all_render_dirty()
            self.main.mark_project_dirty()


    def handle_toggle_skip_images(self, file_paths: list[str], skip_status: bool):
        """
        Handle toggling skip status for images
        
        Args:
            file_paths: List of file paths to update
            skip_status: If True, mark as skipped; if False, mark as not skipped
        """
        file_paths = [path for path in file_paths if path in self.main.image_files]

        if not file_paths:
            return

        changed = False
        for path in file_paths:
            if self.main.image_states.get(path, {}).get('skip', False) != skip_status:
                changed = True
                break
        if not changed:
            return

        command = ToggleSkipImagesCommand(self.main, file_paths, skip_status)
        self.main.mark_render_dirty_for_paths(file_paths)
        stack = self.main.undo_group.activeStack()
        if stack:
            stack.push(command)
        else:
            command.redo()
            self.main.mark_project_dirty()

    def display_image_from_loaded(self, rgb_image, index: int, switch_page: bool = True):
        if not (0 <= index < len(self.main.image_files)):
            return
        file_path = self.main.image_files[index]
        self.main.image_data[file_path] = rgb_image
        
        # Initialize history for new images
        if file_path not in self.main.image_history:
            self.main.image_history[file_path] = [file_path]
            self.main.in_memory_history[file_path] = [rgb_image.copy()]
            self.main.current_history_index[file_path] = 0

        self.display_image(index, switch_page)
        self.register_loaded_image(file_path)

    def set_image(self, rgb_img: np.ndarray, push: bool = True):
        if self.main.curr_img_idx >= 0:
            file_path = self.main.image_files[self.main.curr_img_idx]
            
            # Push the command to the appropriate stack
            command = SetImageCommand(self.main, file_path, rgb_img)
            if push:
                self.main.undo_group.activeStack().push(command)
            else:
                command.redo()

    def load_patch_state(self, file_path: str):
        # for every patch in the persistent store:
        mem_list = self.main.in_memory_patches.setdefault(file_path, [])
        for saved in self.main.image_patches.get(file_path, []):
            match = next((m for m in mem_list if m['hash'] == saved['hash']), None)
            if match:
                prop = {
                    'bbox': saved['bbox'],
                    'image': match['image'],
                    'hash': saved['hash'],
                    'kind': normalize_patch_kind(saved.get('kind', match.get('kind', PATCH_KIND_INPAINT))),
                    'order': int(saved.get('order', match.get('order', 0)) or 0),
                }
            else:
                # load into memory
                ensure_path_materialized(saved['png_path'])
                rgb_img = imk.read_image(saved['png_path'])
                prop = {
                    'bbox': saved['bbox'],
                    'image': rgb_img,
                    'hash': saved['hash'],
                    'kind': normalize_patch_kind(saved.get('kind', PATCH_KIND_INPAINT)),
                    'order': int(saved.get('order', 0) or 0),
                }
                self.main.in_memory_patches[file_path].append(prop)
            
            # draw it
            if not PatchCommandBase.find_matching_item(self.main.image_viewer._scene, prop):   
                PatchCommandBase.create_patch_item(prop, self.main.image_viewer)

    def _current_file_path(self) -> str | None:
        if 0 <= self.main.curr_img_idx < len(self.main.image_files):
            return self.main.image_files[self.main.curr_img_idx]
        return None

    def current_page_has_inpaint_patches(self) -> bool:
        file_path = self._current_file_path()
        if not file_path:
            return False
        return bool(self.main.image_patches.get(file_path, []))

    def apply_restore_stroke(self, payload: dict):
        if not payload:
            return

        file_path = self._current_file_path()
        if not file_path or not self.current_page_has_inpaint_patches():
            self.main.refresh_inpaint_tool_ui()
            return

        image = self.main.image_data.get(file_path)
        if image is None:
            image = self.load_image(file_path)
            if image is not None:
                self.main.image_data[file_path] = image
        if image is None:
            return

        stroke_path = payload.get("path")
        if stroke_path is None:
            return

        stroke_width = max(1, int(payload.get("width", self.main.image_viewer.brush_size)))
        page_index = self.main.curr_img_idx
        if self.main.webtoon_mode:
            page_index = int(payload.get("page_index", self.main.curr_img_idx))
            stroke_path = self.main.image_viewer.webtoon_manager.coordinate_converter.convert_path_to_page_local(
                stroke_path,
                page_index,
            )

        mask = self.main.pipeline.inpainting._generate_mask_from_saved_strokes(
            [{
                "path": stroke_path,
                "width": stroke_width,
                "brush": "#00000000",
                "role": STROKE_ROLE_ADD,
            }],
            image,
        )
        patches = self.main.pipeline.inpainting.extract_patches_from_image(
            mask,
            image,
            kind=PATCH_KIND_RESTORE,
        )
        if not patches:
            return

        if self.main.webtoon_mode:
            for patch in patches:
                x, y, _w, _h = patch["bbox"]
                scene_pos = self.main.image_viewer.page_to_scene_coordinates(
                    page_index,
                    QtCore.QPointF(x, y),
                )
                if scene_pos is not None:
                    patch["scene_pos"] = [scene_pos.x(), scene_pos.y()]
                    patch["page_index"] = page_index

        self.on_inpaint_patches_processed(patches, file_path)
        self.main.mark_project_dirty()
        self.main.refresh_inpaint_tool_ui()

    def save_current_image(self, file_path: str):
        if self.main.webtoon_mode:
            # In webtoon mode, get the visible area image which combines all visible pages
            final_rgb, _ = self.main.image_viewer.get_visible_area_image(paint_all=True)
        else:
            # In regular mode, get the current single image
            final_rgb = self.main.image_viewer.get_image_array(paint_all=True)

        imk.write_image(file_path, final_rgb)

    def save_image_state(self, file: str):
        # For regular mode only
        for blk in self.main.blk_list:
            ensure_text_block_id(blk)
        for item in self.main.image_viewer._scene.items():
            if isinstance(item, MoveableRectItem) and not getattr(item, "block_id", ""):
                rect = item.mapRectToScene(item.rect()).getCoords()
                blk = self.main.rect_item_ctrl.find_corresponding_text_block(rect, 0.5)
                if blk is not None:
                    item.block_id = ensure_text_block_id(blk)
            elif isinstance(item, TextBlockItem) and not getattr(item, "block_id", ""):
                blk = self.main.text_ctrl._find_text_block_for_item(item)
                if blk is not None:
                    item.block_id = ensure_text_block_id(blk)
        existing = dict(self.main.image_states.get(file, {}))
        self.main.image_states[file] = self._build_image_state(
            file,
            self.main.image_viewer.save_state(),
            self.main.image_viewer.save_brush_strokes(),
            self.main.blk_list.copy(),
            existing.get('skip', False),
            existing,
        )
        last_signature = str(existing.get("last_render_signature", "") or "")
        if last_signature and not self.main.image_states[file].get("render_dirty", False):
            project_ctrl = getattr(self.main, "project_ctrl", None)
            if project_ctrl is not None:
                try:
                    current_signature = project_ctrl._render_signature_for_path(
                        file,
                        self.main.image_states[file].get("viewer_state", {}),
                        self.main.get_resolved_export_settings(),
                    )
                    if current_signature != last_signature:
                        self.main.image_states[file]["render_dirty"] = True
                        self.main.refresh_render_dirty_ui()
                except Exception:
                    pass

    def save_current_image_state(self):
        if self.main.curr_img_idx >= 0:
            current_file = self.main.image_files[self.main.curr_img_idx]
            self.save_image_state(current_file)

    def load_image_state(self, file_path: str):
        rgb_image = self.main.image_data[file_path]
        viewer = self.main.image_viewer

        # Avoid repeated repaints while restoring many items during page switches.
        viewer.setUpdatesEnabled(False)
        try:
            # Display the image directly instead of going through SetImageCommand.
            # Page switching doesn't modify the image, so we skip the
            # update_image_history overhead (load_image + np.array_equal + potential
            # temp-file write that runs in SetImageCommand.__init__).
            # Always skip fitInView here: for revisited pages load_state restores
            # the saved transform, and for first-time pages display_image calls
            # fitInView after this method returns.
            viewer.display_image_array(rgb_image, fit=False)

            if file_path in self.main.image_states:
                state = self.main.image_states[file_path]

                viewer_state = state.get('viewer_state', {})
                if not isinstance(viewer_state, dict):
                    viewer_state = {}
                    state['viewer_state'] = viewer_state
                push_to_stack = viewer_state.get('push_to_stack', False)

                self.main.blk_list = list(state.get('blk_list', []))
                viewer.load_state(viewer_state)
                # Block signals to prevent triggering save when loading state
                self.main.s_combo.blockSignals(True)
                self.main.t_combo.blockSignals(True)
                self.main.s_combo.setCurrentText(state.get('source_lang', self.main.s_combo.currentText()))
                self.main.t_combo.setCurrentText(state.get('target_lang', self.main.t_combo.currentText()))
                self.main.s_combo.blockSignals(False)
                self.main.t_combo.blockSignals(False)
                viewer.load_brush_strokes(state.get('brush_strokes', []))

                # add_text_item/add_rectangle used by load_state already emit the
                # viewer's connect_* signals, so no extra signal wiring is needed here.
                if push_to_stack:
                    self.main.undo_stacks[file_path].beginMacro('text_items_rendered')
                    for text_item in viewer.text_items:
                        command = AddTextItemCommand(self.main, text_item)
                        self.main.undo_stacks[file_path].push(command)
                    self.main.undo_stacks[file_path].endMacro()
                    viewer_state.update({'push_to_stack': False})

                self.load_patch_state(file_path)

            self.main.text_ctrl.clear_text_edits()
        finally:
            viewer.setUpdatesEnabled(True)
            viewer.viewport().update()
            self.main.refresh_inpaint_tool_ui()

    def display_image(self, index: int, switch_page: bool = True):
        if 0 <= index < len(self.main.image_files):
            previous_path = self._current_file_path()
            if switch_page:
                try:
                    self.main.text_ctrl._commit_pending_text_command()
                except Exception:
                    pass
                self.save_current_image_state()
                if previous_path and previous_path != self.main.image_files[index]:
                    self.main.project_ctrl.rerender_dirty_page_on_leave(previous_path)
            self.main.curr_img_idx = index
            file_path = self.main.image_files[index]

            # Set the active stack for the current image
            file_path = self.main.image_files[index]
            if file_path in self.main.undo_stacks:
                self.main.undo_group.setActiveStack(self.main.undo_stacks[file_path])
            
            # Check if this image has been displayed before
            first_time_display = file_path not in self.main.displayed_images
            
            self.load_image_state(file_path)
            
            # Handle webtoon mode vs regular mode
            if self.main.webtoon_mode:
                # In webtoon mode, scroll to the specific page using the unified viewer
                self.main.image_viewer.scroll_to_page(index)
                self.main.central_stack.setCurrentWidget(self.main.image_viewer)
            else:
                # Regular mode - display single image
                self.main.central_stack.setCurrentWidget(self.main.image_viewer)

            # If the outer stack is still on the home screen, transition to the editor
            try:
                if self.main._center_stack.currentWidget() is self.main.startup_home:
                    self.main.show_main_page()
            except Exception:
                pass

            self.main.central_stack.layout().activate()
            
            # Fit in view only if it's the first time displaying this image and not in webtoon mode
            if first_time_display and not self.main.webtoon_mode:
                self.main.image_viewer.fitInView()
                self.main.displayed_images.add(file_path)  # Mark this image as displayed
            self.main.refresh_inpaint_tool_ui()

    def on_image_processed(self, index: int, image: np.ndarray, image_path: str):
        file_on_display = self.main.image_files[self.main.curr_img_idx]
        current_batch_file = self.main.selected_batch[index] if self.main.selected_batch else self.main.image_files[index]
        self._clear_page_skip_error(current_batch_file)
        if image_path != current_batch_file:
            self._clear_page_skip_error(image_path)
        
        if current_batch_file == file_on_display:
            self.set_image(image)
        else:
            command = SetImageCommand(self.main, image_path, image, False)
            self.main.undo_stacks[current_batch_file].push(command)
            self.main.image_data[image_path] = image

    def on_render_state_ready(self, file_path: str):
        """Refresh the currently visible page when batch render state is finalized.

        This closes a race where page selection occurs mid-batch: inpaint patches
        may appear first, while text items become available slightly later in
        image_states. We reload the current page state once the render payload is ready.
        """
        if self.main.webtoon_mode:
            return
        if self.main.curr_img_idx < 0 or self.main.curr_img_idx >= len(self.main.image_files):
            return
        current_file = self.main.image_files[self.main.curr_img_idx]
        if current_file != file_path:
            return

        viewer_state = self.main.image_states.get(file_path, {}).get('viewer_state', {})
        if not viewer_state or not viewer_state.get('text_items_state'):
            return

        # 표시 중인 페이지를 갱신해도 다른 페이지로 가는 자동 이동은 유지한다.
        if self._runtime_nav_target is None:
            self.invalidate_pending_nav_loads()

        # Only refresh text items; do not call display_image/load_state because that
        # reapplies saved transform and causes visible zoom/pan jumps.
        viewer = self.main.image_viewer
        viewer.setUpdatesEnabled(False)
        try:
            viewer.clear_text_items()
            self.main.curr_tblock_item = None
            self.main.curr_tblock = None
            self.main.text_ctrl.clear_text_edits()

            # Reload blk_list so that clicking a text item can find the
            # corresponding TextBlock (with OCR text) for s_text_edit.
            stored_blk_list = self.main.image_states.get(file_path, {}).get('blk_list', [])
            self.main.blk_list = stored_blk_list.copy() if stored_blk_list else []

            for data in viewer_state.get('text_items_state', []):
                viewer.add_text_item(data)

            self.load_patch_state(file_path)

            if viewer_state.get('push_to_stack', False):
                stack = self.main.undo_stacks.get(file_path)
                if stack:
                    stack.beginMacro('text_items_rendered')
                    for text_item in viewer.text_items:
                        command = AddTextItemCommand(self.main, text_item)
                        stack.push(command)
                    stack.endMacro()
                viewer_state['push_to_stack'] = False
        finally:
            viewer.setUpdatesEnabled(True)
            viewer.viewport().update()
            self.main.refresh_inpaint_tool_ui()

    def on_image_skipped(self, image_path: str, skip_reason: str, error: str):
        summarized_error = self._summarize_skip_error(error)
        if hasattr(self.main, "register_batch_skip"):
            self.main.register_batch_skip(image_path, skip_reason, error)

        if self._is_content_flagged_error(error):
            reason = summarized_error.split(": ")[-1] if ": " in summarized_error else summarized_error
            file_name = os.path.basename(image_path)
            flagged_msg = Messages.get_content_flagged_text(
                details=reason,
                context=skip_reason,
            )
            skip_prefix = QtCore.QCoreApplication.translate("Messages", "Skipping:")
            text = f"{skip_prefix} {file_name}\n{flagged_msg}"
        else:
            text = self._build_skip_message(image_path, skip_reason, summarized_error)
        dayu_type = self._resolve_skip_message_type(skip_reason, error)
        self._page_skip_errors[image_path] = {
            "text": text,
            "dayu_type": dayu_type,
            "dismissed": False,
        }

        # If user is currently on this page, show the page-scoped message immediately
        # with no duration; keep transient behavior for all other pages.
        if self._current_file_path() == image_path:
            self._hide_active_page_skip_error()
            self._show_page_skip_error_for_file(image_path)
            return

        self._show_transient_skip_notice(text, dayu_type)
        if self._active_page_error_path == image_path:
            self._hide_active_page_skip_error()
            self._show_page_skip_error_for_file(image_path)

    def on_inpaint_patches_processed(self, patches: list, file_path: str):
        target_stack = self.main.undo_stacks[file_path]

        # Decide visibility against the viewer's *actual* mode state.
        # During webtoon->regular transitions, main.webtoon_mode may flip
        # before the viewer scene is fully switched.
        should_display = False
        if self.main.image_viewer.webtoon_mode:
            # In webtoon mode, display patches for pages that are currently loaded/visible
            loaded_pages = self.main.image_viewer.webtoon_manager.loaded_pages
            page_index = None
            # Find the page index for this file path
            if file_path in self.main.image_files:
                page_index = self.main.image_files.index(file_path)
            if page_index is not None and page_index in loaded_pages:
                should_display = True
        else:
            # Regular mode: only draw when page navigation is stable.
            # If user clicks pages rapidly, currentRow can point to a page
            # that hasn't finished async loading yet; drawing during that
            # transition can place patches on the wrong scene/page.
            current_row = self.main.page_list.currentRow()
            nav_stable = current_row == self.main.curr_img_idx
            file_on_display = (
                self.main.image_files[self.main.curr_img_idx]
                if (0 <= self.main.curr_img_idx < len(self.main.image_files))
                else None
            )
            should_display = (
                nav_stable and
                file_path == file_on_display and
                self.main.central_stack.currentWidget() == self.main.image_viewer and
                self.main.image_viewer.hasPhoto()
            )

        # Create the command for the specific page
        command = PatchInsertCommand(self.main, patches, file_path, display=should_display)
        target_stack.push(command)
        self.main.refresh_inpaint_tool_ui()

    def apply_inpaint_patches(self, patches):
        command = PatchInsertCommand(self.main, patches, self.main.image_files[self.main.curr_img_idx])
        self.main.undo_group.activeStack().push(command)
        self.main.refresh_inpaint_tool_ui()

    def cleanup(self):
        """Clean up resources, including the lazy loader."""
        self._close_transient_skip_notice()
        self._hide_active_page_skip_error()
        if hasattr(self, 'page_list_loader'):
            self.page_list_loader.shutdown()
