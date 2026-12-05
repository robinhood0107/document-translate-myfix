from __future__ import annotations

import os
import json
import requests
import logging
import traceback
import gc
import imkit as imk
import numpy as np
import time
from collections import deque
from typing import TYPE_CHECKING, Any, Mapping
from typing import List
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QColor

from modules.detection.processor import TextBlockDetector
from modules.ocr.selection import resolve_ocr_engine
from modules.ocr.common.result_contract import (
    PROCESSING_ACTION_TRANSLATE_INPAINT,
    finalize_ocr_processing_contract,
    finalize_ocr_processing_contracts,
    select_translate_inpaint_blocks,
)
from modules.translation.processor import Translator
from modules.utils.textblock import (
    sort_blk_list,
    text_block_identity_map,
    text_block_source_output_rows,
)
from modules.utils.pipeline_config import get_config, get_inpainter_runtime
from modules.utils.image_utils import generate_mask, restore_original_for_block_masks
from modules.utils.language_utils import get_language_code, is_no_space_lang
from modules.utils.ocr_quality import summarize_ocr_quality
from modules.utils.correction_dictionary import (
    apply_ocr_result_dictionary,
    apply_translation_result_dictionary,
)
from modules.utils.debug_artifacts import (
    active_debug_page_directory,
    atomic_debug_image,
)
from modules.utils.ocr_debug import (
    all_empty_blocks_are_rejected,
    drop_embedded_ui_ocr_blocks,
    drop_rejected_empty_ocr_blocks,
    export_ocr_debug_artifacts,
    is_block_ocr_empty,
    is_bubble_panel_text_candidate,
    is_embedded_ui_panel_layout_review_candidate,
    split_inpaint_protected_ocr_blocks,
)
from modules.utils.inpaint_debug import (
    build_detector_overlay,
    build_inpaint_debug_metadata,
    export_inpaint_debug_artifacts,
    has_debug_exports,
)
from modules.utils.inpaint_cleanup import apply_duplicate_bubble_inner_fill
from modules.utils.inpaint_composite import (
    composite_with_edit_mask,
    exclude_protected_pixels,
)
from modules.utils.export_paths import (
    build_export_timestamp,
    export_run_root,
    reserve_export_run_token,
    resolve_export_directory,
)
from modules.utils.automatic_output import (
    build_archive_page_file_name,
    build_archive_staging_dir,
    build_output_file_name,
    is_single_archive_mode,
    write_archive_image,
    write_output_image,
)
from modules.utils.render_style_policy import (
    VERTICAL_ALIGNMENT_CENTER,
    resolve_render_text_color,
)
from modules.utils.exceptions import OperationCancelledError
from modules.utils.translator_utils import get_raw_translation, get_raw_text, format_translations
from modules.rendering.render import (
    apply_strict_render_viewer_state_guard,
    build_duplicate_bubble_render_key,
    build_render_rects_for_block,
    build_text_item_layout_geometry,
    describe_auto_render_review_status_gate,
    describe_render_text_sanitization,
    describe_render_text_markup,
    describe_text_free_large_mask_gate,
    describe_text_free_render_mask_gate,
    describe_text_free_render_translation_gate,
    describe_text_free_underfill_gate,
    get_best_render_area,
    get_render_fit_clearance_for_block,
    is_vertical_block,
    pyside_word_wrap,
    refit_detected_bubble_text_if_underfilled,
    register_duplicate_bubble_render_key,
    resolve_text_free_manga_layout,
    select_blocks_for_original_restore_after_render,
    should_skip_short_render_translation,
    should_use_strict_render_symbols,
)
from modules.utils.device import resolve_device
from modules.utils.image_safety import (
    ESTIMATED_PEAK_BYTES_PER_PIXEL,
    classify_memory_error,
    inspect_image_dimensions,
    wait_for_host_memory_headroom,
)
from app.path_materialization import ensure_path_materialized
from app.ui.canvas.save_renderer import ImageSaveRenderer
from app.ui.canvas.text_item import OutlineInfo, OutlineType
from app.ui.canvas.text.text_item_properties import TextItemProperties
from app.ui.messages import Messages
from .cache_manager import CacheManager
from .block_detection import BlockDetectionHandler
from .inpainting import InpaintingHandler
from .ocr_handler import OCRHandler
from .performance_telemetry import PipelinePerformanceTelemetry

if TYPE_CHECKING:
    from controller import ComicTranslate

logger = logging.getLogger(__name__)


class BatchProcessor:
    """Handles batch processing of comic translation."""
    
    def __init__(
            self, 
            main_page: ComicTranslate, 
            cache_manager: CacheManager, 
            block_detection_handler: BlockDetectionHandler, 
            inpainting_handler: InpaintingHandler, 
            ocr_handler: OCRHandler 
        ):
        
        self.main_page = main_page
        self.cache_manager = cache_manager
        # Use shared handlers from the main pipeline
        self.block_detection = block_detection_handler
        self.inpainting = inpainting_handler
        self.ocr_handler = ocr_handler
        self._run_started_at: float | None = None
        self._page_started_at: float | None = None
        self._progress_image_path: str | None = None
        self._recent_page_durations = deque(maxlen=5)
        self.performance_telemetry = PipelinePerformanceTelemetry()
        self.last_performance_stats: dict = {}

    def _emit_benchmark_event(self, tag: str, image_path: str | None = None, **extra) -> None:
        workflow_mode = ""
        try:
            settings_getter = getattr(self, "_settings_page", None)
            settings_page = (
                settings_getter()
                if callable(settings_getter)
                else self.main_page.settings_page
            )
            workflow_mode = str(settings_page.get_workflow_mode() or "")
        except Exception:
            workflow_mode = ""
        payload = {
            "pipeline_mode": "batch",
            "run_type": self._current_run_type(),
            "product_pipeline_entrypoint": True,
            "workflow_mode": workflow_mode,
            "alignment_id": 1,
            "vertical_alignment_id": 1,
            "runner_render_mode": "product",
        }
        if image_path:
            payload["image_path"] = image_path
            payload["image_name"] = os.path.basename(image_path)
        payload.update(extra)
        telemetry = self._performance_telemetry()
        payload.update(
            telemetry.observe_event(
                tag,
                image_path=image_path,
                payload=payload,
            )
        )
        if tag == "batch_run_start":
            register_telemetry = getattr(
                self.main_page,
                "register_batch_telemetry",
                None,
            )
            if callable(register_telemetry):
                register_telemetry(telemetry)
        if "performance_stats" in payload:
            self.last_performance_stats = dict(payload["performance_stats"])
        try:
            self.main_page.emit_memlog(tag, **payload)
        except Exception:
            pass

    def _performance_telemetry(self) -> PipelinePerformanceTelemetry:
        telemetry = getattr(self, "performance_telemetry", None)
        if not isinstance(telemetry, PipelinePerformanceTelemetry):
            telemetry = PipelinePerformanceTelemetry()
            self.performance_telemetry = telemetry
        if not hasattr(self, "last_performance_stats"):
            self.last_performance_stats = {}
        return telemetry

    def _record_runtime_performance(
        self,
        *,
        service: str,
        operation: str,
        elapsed_ms: float,
        outcome: str = "completed",
    ) -> None:
        self._performance_telemetry().record_runtime_duration(
            service=service,
            operation=operation,
            elapsed_ms=elapsed_ms,
            outcome=outcome,
        )

    def _record_runtime_transition(
        self,
        *,
        service: str,
        to_state: str,
        from_state: str | None = None,
        elapsed_ms: float = 0.0,
        outcome: str = "completed",
    ) -> None:
        self._performance_telemetry().record_runtime_transition(
            service=service,
            from_state=from_state,
            to_state=to_state,
            elapsed_ms=elapsed_ms,
            outcome=outcome,
        )

    def _record_performance_workload(
        self,
        stage: str,
        **features,
    ) -> None:
        self._performance_telemetry().record_workload_features(
            stage,
            features,
        )

    def _record_performance_detail(
        self,
        *,
        stage: str,
        operation: str,
        elapsed_ms: float,
        count: int = 1,
        outcome: str = "completed",
        workload: dict | None = None,
    ) -> None:
        self._performance_telemetry().record_stage_detail(
            stage=stage,
            operation=operation,
            elapsed_ms=elapsed_ms,
            count=count,
            outcome=outcome,
            workload=workload,
        )

    def _measure_performance(
        self,
        *,
        stage: str,
        operation: str,
        workload: dict | None = None,
        node_id: str = "",
        dependencies: tuple[str, ...] = (),
        service: str = "",
    ):
        return self._performance_telemetry().measure(
            stage=stage,
            operation=operation,
            workload=workload,
            node_id=node_id,
            dependencies=dependencies,
            service=service,
        )

    def _sample_performance_resources(self, label: str) -> None:
        telemetry = self._performance_telemetry()
        if telemetry.resource_sampling_enabled:
            telemetry.sample_resources(label)

    @staticmethod
    def _benchmark_stage_ceiling() -> str:
        return str(os.environ.get("CT_BENCH_STAGE_CEILING", "") or "").strip().lower()

    def skip_save(self, directory, timestamp, base_name, extension, archive_bname, image):
        logger.info("Skipping fallback translated image save for '%s'.", base_name)

    @staticmethod
    def _format_duration(seconds: float | None) -> str:
        if seconds is None or seconds < 0:
            return "n/a"
        total_seconds = int(round(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def observe_progress(
        self,
        stage_name: str,
        index: int,
        total: int,
        step: int,
        steps: int,
    ) -> dict[str, float | None]:
        """진행률과 남은 시간을 하나의 출처로 계산한다.

        레거시 파이프라인은 한 페이지가 모든 단계를 지나므로, 페이지 단위 외삽이
        맞는 모델이다. stage-batched 는 전제가 달라 이 훅을 재정의한다.
        """

        total_units = max(total * steps, 1)
        current_units = min(max(index * steps + step, 0), total_units)
        return {
            "progress_fraction": current_units / total_units,
            "eta_seconds": self._estimate_eta_seconds(index, total),
        }

    def describe_progress(self, stage_name: str, index: int, total: int) -> str:
        """진행 메시지. 파이프라인 모양에 맞는 문장을 쓴다."""

        return f"{index + 1}/{total} 페이지 {stage_name} 단계 진행 중..."

    def _estimate_eta_seconds(self, index: int, total: int) -> float | None:
        if self._run_started_at is None:
            return None
        completed_pages = max(index, 0)
        if completed_pages <= 0:
            return None
        recent = list(self._recent_page_durations)
        avg_page = (sum(recent) / len(recent)) if recent else ((time.monotonic() - self._run_started_at) / completed_pages)
        remaining_pages = max(total - index, 0)
        return avg_page * remaining_pages

    def _log_page_start(self, index: int, total: int, image_path: str) -> None:
        self._progress_image_path = image_path
        self._page_started_at = time.monotonic()
        run_elapsed = (self._page_started_at - self._run_started_at) if self._run_started_at is not None else None
        logger.info(
            "Batch page start: page=%d/%d image=%s elapsed=%s eta=%s",
            index + 1,
            total,
            os.path.basename(image_path),
            self._format_duration(run_elapsed),
            self._format_duration(self._estimate_eta_seconds(index, total)),
        )
        self._report_runtime_progress(
            phase="pipeline",
            service="batch",
            status="starting",
            step_key="page_start",
            stage_name="page_start",
            message=f"{index + 1}/{total} 페이지를 준비하는 중...",
            page_index=index,
            page_total=total,
            image_name=os.path.basename(image_path),
        )

    def _log_page_done(
        self,
        index: int,
        total: int,
        image_path: str,
        *,
        preview_path: str = "",
    ) -> None:
        now = time.monotonic()
        page_elapsed = None
        if self._page_started_at is not None:
            page_elapsed = now - self._page_started_at
            self._recent_page_durations.append(page_elapsed)
        run_elapsed = (now - self._run_started_at) if self._run_started_at is not None else None
        avg_page = (sum(self._recent_page_durations) / len(self._recent_page_durations)) if self._recent_page_durations else None
        remaining_pages = max(total - (index + 1), 0)
        eta = (avg_page * remaining_pages) if avg_page is not None else None
        logger.info(
            "Batch page done: page=%d/%d image=%s page_elapsed=%s elapsed=%s avg_page=%s eta=%s",
            index + 1,
            total,
            os.path.basename(image_path),
            self._format_duration(page_elapsed),
            self._format_duration(run_elapsed),
            self._format_duration(avg_page),
            self._format_duration(eta),
        )
        self._report_runtime_progress(
            phase="pipeline",
            service="batch",
            status="completed",
            step_key="page_done",
            stage_name="page_done",
            message=f"{index + 1}/{total} 페이지 처리가 완료되었습니다.",
            page_index=index,
            page_total=total,
            image_name=os.path.basename(image_path),
            preview_path=preview_path,
            panel_state="running",
            panel_message_level="success",
        )

    def _report_residue_cleanup(
        self,
        *,
        index: int,
        total: int,
        image_path: str,
        cleanup_stats: dict,
    ) -> None:
        """인페인팅 잔여 텍스트 재정리 결과를 파이프라인 상태 스트림에도 알린다.

        residue pass 는 인페인팅 단계 안에서 도는 후처리라서, 그 사실이 로그에
        드러나지 않으면 별개의 알 수 없는 단계처럼 보인다. inpaint-all 과 같은
        stage_name 을 써서 이 로그가 인페인팅에 속한다는 걸 명시한다.
        """

        if not cleanup_stats or not cleanup_stats.get("applied"):
            return
        self._report_runtime_progress(
            phase="pipeline",
            service="batch",
            status="running",
            step_key="inpaint-residue-cleanup",
            stage_name="inpaint-all",
            message=(
                f"[{index + 1}/{total}] 인페인팅 후처리(잔여 텍스트 재정리): "
                f"block={cleanup_stats.get('block_count', 0)} "
                f"component={cleanup_stats.get('component_count', 0)}"
            ),
            page_index=index,
            page_total=total,
            image_name=os.path.basename(image_path),
        )

    def _report_runtime_progress(self, **payload):
        callback = getattr(self.main_page, "report_runtime_progress", None)
        if not callable(callback):
            return
        payload = dict(payload)
        source_preview = str(payload.pop("source_preview_path", "") or "").strip()
        if (
            source_preview
            and not str(payload.get("preview_path") or "").strip()
            and str(payload.get("status") or "").strip().lower() == "running"
            and str(payload.get("step_key") or "").strip() != "save-and-finish"
        ):
            payload["preview_path"] = source_preview
            payload["preview_kind"] = "source_fallback"
        try:
            callback(payload)
        except Exception:
            logger.debug("Failed to forward automatic progress payload.", exc_info=True)

    # 레거시 페이지별 파이프라인의 단계 이름. 한 페이지가 이 단계들을 차례로 지난다.
    STAGE_NAMES_BY_STEP = {
        0: 'start-image',
        1: 'text-block-detection',
        2: 'ocr-processing',
        3: 'pre-inpaint-setup',
        4: 'generate-mask',
        5: 'inpainting',
        7: 'translation',
        9: 'text-rendering-prepare',
        10: 'save-and-finish',
    }

    def emit_progress(self, index, total, step, steps, change_name, stage_name=None):
        """Wrapper around main_page.progress_update.emit that logs current batch position with ETA.

        `stage_name` 을 주면 그 이름을 그대로 쓴다. 숫자 step 에서 이름을 되찾는 방식은
        오해를 만들었다. stage-batched 의 step 3 은 마스크 생성과 LaMa 통과를 모두 하는
        단계인데, 레거시 표에서 3 은 `pre-inpaint-setup` 이라 "인페인트 준비" 라는 이름이
        366 줄 찍혔다. 이제 단계가 자기 이름을 직접 말한다.
        """

        stage_name = str(stage_name or "").strip() or self.STAGE_NAMES_BY_STEP.get(
            step, f'stage-{step}'
        )
        image_name = os.path.basename(self._progress_image_path) if self._progress_image_path else '-'
        run_elapsed = (time.monotonic() - self._run_started_at) if self._run_started_at is not None else None
        page_elapsed = (time.monotonic() - self._page_started_at) if self._page_started_at is not None else None
        # 진행률과 남은 시간은 한 곳에서만 계산한다. 예전에는 파이프라인과 UI 트래커가
        # 각자 추정해서 같은 순간에 2초와 23분으로 갈렸다.
        progress = self.observe_progress(stage_name, index, total, step, steps)
        percent = progress["progress_fraction"] * 100.0
        eta_seconds = progress["eta_seconds"]
        logger.info(
            "Batch progress: page=%d/%d image=%s stage=%s overall=%.1f%% elapsed=%s page_elapsed=%s eta=%s",
            index + 1 if total else 0,
            total,
            image_name,
            stage_name,
            percent,
            self._format_duration(run_elapsed),
            self._format_duration(page_elapsed),
            self._format_duration(eta_seconds),
        )
        if step > 0:
            self._report_runtime_progress(
                phase="pipeline",
                service="batch",
                status="running",
                step_key=stage_name,
                stage_name=stage_name,
                message=self.describe_progress(stage_name, index, total),
                page_index=index,
                page_total=total,
                image_name=image_name,
                source_preview_path=self._progress_image_path,
                # 트래커는 이 값을 그대로 쓴다. 다시 추정하지 않는다.
                eta_seconds=eta_seconds,
                progress_fraction=progress["progress_fraction"],
            )
        self.main_page.progress_update.emit(index, total, step, steps, change_name)

    def log_skipped_image(self, directory, timestamp, image_path, reason="", full_traceback=""):
        # Deprecated: skip details are captured by batch reporting/UI signals.
        return

    def _is_cancelled(self) -> bool:
        checker = getattr(self.main_page, "is_current_task_cancelled", None)
        if callable(checker):
            try:
                return bool(checker())
            except Exception:
                pass
        worker = getattr(self.main_page, "current_worker", None)
        return bool(worker and worker.is_cancelled)

    def _current_run_type(self) -> str:
        return str(getattr(self.main_page, "_current_batch_run_type", "batch") or "batch")

    def _ocr_quality_metrics(self, quality: dict | None) -> dict[str, int]:
        quality = quality or {}
        return {
            "ocr_total_block_count": int(quality.get("block_count", 0) or 0),
            "ocr_empty_block_count": int(quality.get("empty", 0) or 0),
            # Treat suspiciously short OCR outputs as low-quality block candidates.
            "ocr_low_quality_block_count": int(quality.get("single_char_like", 0) or 0),
        }

    def _translation_benchmark_metrics(self, translator) -> dict[str, int | float]:
        engine = getattr(translator, "engine", None)
        stats = getattr(engine, "last_benchmark_stats", {}) if engine is not None else {}
        metrics: dict[str, int | float] = {
            "gemma_json_retry_count": int(stats.get("gemma_json_retry_count", 0) or 0),
            "gemma_chunk_retry_events": int(stats.get("gemma_chunk_retry_events", 0) or 0),
            "gemma_truncated_count": int(stats.get("gemma_truncated_count", 0) or 0),
            "gemma_empty_content_count": int(stats.get("gemma_empty_content_count", 0) or 0),
            "gemma_request_retry_count": int(stats.get("gemma_request_retry_count", 0) or 0),
        }
        for key, value in stats.items():
            if not str(key).startswith("gemma_") or isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                metrics[str(key)] = value
        return metrics

    def _handle_legacy_inpaint_failure(
        self,
        *,
        index: int,
        total_images: int,
        image_path: str,
        directory: str,
        export_token: str,
        base_name: str,
        extension: str,
        archive_bname: str,
        image,
        error: Exception,
        page_ocr_metrics: dict | None = None,
        page_translation_metrics: dict | None = None,
    ) -> None:
        err_msg = str(error)
        detail = f"{type(error).__name__}: {error}\n\n{traceback.format_exc()}"
        memory_error_kind = classify_memory_error(error)
        logger.exception("Inpaint processing failed: %s", err_msg)
        self.main_page.image_ctrl.update_processing_summary(
            image_path,
            {
                "last_failure_reason": err_msg,
                **(
                    {"last_failure_kind": f"{memory_error_kind}-memory"}
                    if memory_error_kind
                    else {}
                ),
            },
        )
        self.main_page.image_ctrl.mark_processing_stage(
            image_path,
            "inpaint",
            "failed",
            reason=err_msg,
        )
        self._emit_benchmark_event(
            "page_failed",
            image_path=image_path,
            image_index=index,
            total_images=total_images,
            failed_stage="inpaint",
            reason=err_msg,
            memory_error_kind=memory_error_kind,
            **(page_ocr_metrics or {}),
            **(page_translation_metrics or {}),
        )
        self.skip_save(directory, export_token, base_name, extension, archive_bname, image)
        self.main_page.image_skipped.emit(image_path, "inpaint", detail)
        self.log_skipped_image(directory, export_token, image_path, f"Inpaint: {err_msg}", detail)

    def _effective_export_settings(self, settings_page) -> dict:
        return dict(self.main_page.get_resolved_export_settings())

    def _preview_export_key(self, stage_key: str) -> str:
        return {
            "detector_overlay": "export_detector_overlay",
            "raw_mask": "export_raw_mask",
            "mask_overlay": "export_mask_overlay",
            "cleanup_delta": "export_cleanup_mask_delta",
            "inpainted_image": "export_inpainted_image",
        }.get(stage_key, "")

    def _preview_export_enabled(self, export_settings: dict | None, stage_key: str) -> bool:
        export_key = self._preview_export_key(stage_key)
        return bool(export_key and (export_settings or {}).get(export_key, False))

    def _emit_intermediate_preview(
        self,
        *,
        index: int,
        total: int,
        image_path: str,
        stage_key: str,
        stage_label: str,
        preview_path: str,
        temporary: bool = False,
    ) -> None:
        if not preview_path:
            return
        self._report_runtime_progress(
            phase="pipeline",
            service="batch",
            status="running",
            step_key=f"preview_{stage_key}",
            stage_name=stage_key,
            message=f"{index + 1}/{total} 페이지 {stage_label} 미리보기를 표시합니다.",
            page_index=index,
            page_total=total,
            image_name=os.path.basename(image_path),
            preview_path=preview_path,
            preview_stage=stage_key,
            preview_kind=stage_label,
            temporary_preview=bool(temporary),
        )

    def _emit_intermediate_preview_disabled(
        self,
        *,
        stage_key: str,
        stage_label: str,
        index: int,
        total: int,
        image_path: str,
    ) -> None:
        notices = getattr(self.main_page, "_intermediate_preview_disabled_notices", None)
        if notices is None:
            notices = set()
            setattr(self.main_page, "_intermediate_preview_disabled_notices", notices)
        if stage_key in notices:
            return
        notices.add(stage_key)
        self._report_runtime_progress(
            phase="pipeline",
            service="batch",
            status="running",
            step_key=f"preview_{stage_key}_disabled",
            stage_name=stage_key,
            message=(
                f"[{index + 1}/{total}] {stage_label} 미리보기: 디버그 export의 해당 체크가 꺼져 있어 "
                f"이번 실행(총 {total}페이지)에서는 생성하지 않습니다."
            ),
            detail=f"{self._preview_export_key(stage_key) or stage_key}=False",
            page_index=index,
            page_total=total,
            image_name=os.path.basename(image_path),
            preview_disabled_reason="intermediate_preview_disabled",
        )

    def _maybe_emit_preview_image(
        self,
        *,
        index: int,
        total: int,
        image_path: str,
        stage_key: str,
        stage_label: str,
        export_settings: dict | None,
        preferred_path: str = "",
    ) -> None:
        if not self._preview_export_enabled(export_settings, stage_key):
            self._emit_intermediate_preview_disabled(
                stage_key=stage_key,
                stage_label=stage_label,
                index=index,
                total=total,
                image_path=image_path,
            )
            return
        if preferred_path and os.path.isfile(preferred_path):
            self._emit_intermediate_preview(
                index=index,
                total=total,
                image_path=image_path,
                stage_key=stage_key,
                stage_label=stage_label,
                preview_path=preferred_path,
                temporary=False,
            )
            return
        self._report_runtime_progress(
            phase="pipeline",
            service="batch",
            status="running",
            step_key=f"preview_{stage_key}_missing",
            stage_name=stage_key,
            message=f"{stage_label} 미리보기 파일을 찾지 못해 표시하지 못했습니다.",
            page_index=index,
            page_total=total,
            image_name=os.path.basename(image_path),
            preview_disabled_reason="preview_file_missing",
        )

    def _resolve_export_token(
        self,
        directory: str,
        base_timestamp: str,
        source_name: str | None = None,
    ) -> str:
        cache = getattr(self, "_export_run_tokens", None)
        if cache is None:
            cache = {}
            self._export_run_tokens = cache
        return reserve_export_run_token(directory, base_timestamp, cache, source_name=source_name)

    def _write_json_exports(
        self,
        directory: str,
        timestamp: str,
        archive_bname: str,
        image_path: str,
        image,
        blk_list,
        page_state: dict,
        source_lang: str,
        export_settings: dict,
    ) -> None:
        page_base_name = os.path.splitext(os.path.basename(image_path))[0]
        blocks = list(blk_list or [])
        export_root = export_run_root(directory, timestamp, archive_bname)

        if export_settings.get("export_raw_text", False):
            path = os.path.join(export_root, "raw_texts", archive_bname)
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, f"{page_base_name}_raw.json"), "w", encoding="UTF-8") as file:
                file.write(get_raw_text(blocks))

        if export_settings.get("export_translated_text", False):
            path = os.path.join(export_root, "translated_texts", archive_bname)
            os.makedirs(path, exist_ok=True)
            with open(os.path.join(path, f"{page_base_name}_translated.json"), "w", encoding="UTF-8") as file:
                file.write(get_raw_translation(blocks))

        if export_settings.get("export_ocr_debug", False):
            ocr_summary = page_state.get("processing_summary", {})
            debug_path = active_debug_page_directory(
                self.main_page,
                image_path,
            )
            if debug_path:
                try:
                    export_ocr_debug_artifacts(
                        debug_path,
                        page_base_name,
                        image,
                        blocks,
                        ocr_summary.get("ocr_engine", ""),
                        page_state.get("source_lang", source_lang),
                        flat_names=True,
                    )
                except Exception:
                    logger.warning(
                        "OCR diagnostic export failed open for %s.",
                        os.path.basename(image_path),
                        exc_info=True,
                    )

    def _build_cleanup_delta_mask(self, base_mask, final_mask):
        if base_mask is None and final_mask is None:
            return None
        if final_mask is None:
            return None
        final_arr = np.asarray(final_mask)
        if final_arr.ndim == 3:
            final_arr = final_arr[:, :, 0]
        if base_mask is None:
            base_arr = np.zeros_like(final_arr, dtype=np.uint8)
        else:
            base_arr = np.asarray(base_mask)
            if base_arr.ndim == 3:
                base_arr = base_arr[:, :, 0]
        return np.where((final_arr > 0) & (base_arr <= 0), 255, 0).astype(np.uint8)

    def _write_inpainted_debug_image(
        self,
        *,
        export_root: str,
        archive_bname: str,
        image_path: str,
        cleaned_image,
        export_settings: dict,
    ) -> str:
        if not export_settings.get("export_inpainted_image", False):
            return ""
        page_base_name = os.path.splitext(os.path.basename(image_path))[0]
        output_dir = os.path.join(export_root, "inpainted_images", archive_bname)
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir,
            build_output_file_name(
                page_base_name,
                "cleaned",
                image_path,
                export_settings,
            ),
        )
        output_path = write_output_image(
            output_path,
            cleaned_image,
            source_path=image_path,
            resolved_settings=export_settings,
        )
        return output_path

    def _write_detector_overlay_debug_image(
        self,
        *,
        export_root: str,
        archive_bname: str,
        image_path: str,
        image,
        blk_list,
        export_settings: dict,
    ) -> str:
        if not export_settings.get("export_detector_overlay", False):
            return ""
        output_dir = active_debug_page_directory(
            self.main_page,
            image_path,
        )
        if not output_dir:
            return ""
        try:
            return atomic_debug_image(
                output_dir,
                "detector-overlay.png",
                build_detector_overlay(image, blk_list or []),
            )
        except Exception:
            logger.warning(
                "Detector diagnostic export failed open for %s.",
                os.path.basename(image_path),
                exc_info=True,
            )
            return ""

    def _write_inpaint_debug_exports(
        self,
        *,
        export_root: str,
        archive_bname: str,
        image_path: str,
        image,
        blk_list,
        export_settings: dict,
        raw_mask,
        final_mask,
        detector_key: str,
        detector_engine: str,
        detector_device: str,
        inpainter_key: str,
        hd_strategy: str,
        cleanup_stats: dict | None,
        mask_details: dict | None = None,
        inpainter_backend: str = "unknown",
        inpaint_runtime_diagnostics: dict | None = None,
    ) -> dict[str, str]:
        if not has_debug_exports(export_settings):
            return {}
        page_output_dir = active_debug_page_directory(
            self.main_page,
            image_path,
        )
        if not page_output_dir:
            return {}
        mask_details = mask_details or {}
        base_mask = mask_details.get("legacy_base_mask", raw_mask if raw_mask is not None else mask_details.get("final_mask", final_mask))
        cleanup_delta = self._build_cleanup_delta_mask(base_mask, final_mask)
        residue_mask = (cleanup_stats or {}).get("residue_mask") if cleanup_stats else None
        mask_overlay_mask = mask_details.get("final_mask", final_mask)
        metadata = build_inpaint_debug_metadata(
            image_path=image_path,
            run_type=self._current_run_type(),
            detector_key=detector_key,
            detector_engine=detector_engine,
            device=detector_device,
            inpainter=inpainter_key,
            hd_strategy=hd_strategy,
            blocks=blk_list or [],
            raw_mask=raw_mask,
            final_mask=final_mask,
            final_mask_pre_expand=mask_details.get("final_mask_pre_expand"),
            final_mask_post_expand=mask_details.get("final_mask_post_expand"),
            residue_mask=residue_mask,
            cleanup_delta=cleanup_delta,
            cleanup_stats=cleanup_stats,
            mask_refiner=str(mask_details.get("mask_refiner", "legacy_bbox") or "legacy_bbox"),
            protect_mask_applied=bool(mask_details.get("keep_existing_lines", False)),
            protect_mask=mask_details.get("protect_mask"),
            refiner_backend=str(mask_details.get("refiner_backend", "legacy") or "legacy"),
            refiner_device=str(mask_details.get("refiner_device", "cpu") or "cpu"),
            inpainter_backend=inpainter_backend,
            legacy_base_mask=mask_details.get("legacy_base_mask"),
            hard_box_rescue_mask=mask_details.get("hard_box_rescue_mask"),
            hard_box_applied_count=int(mask_details.get("hard_box_applied_count", 0) or 0),
            hard_box_reason_totals=dict(mask_details.get("hard_box_reason_totals", {}) or {}),
            mask_quality_policy=str(mask_details.get("mask_quality_policy", "") or ""),
            mask_policy_bubble_clamp_applied_count=int(
                mask_details.get("mask_policy_bubble_clamp_applied_count", 0) or 0
            ),
            mask_policy_text_free_glyph_applied_count=int(
                mask_details.get("mask_policy_text_free_glyph_applied_count", 0) or 0
            ),
            mask_policy_removed_pixel_count=int(mask_details.get("mask_policy_removed_pixel_count", 0) or 0),
            mask_policy_outside_bubble_removed_pixel_count=int(
                mask_details.get("mask_policy_outside_bubble_removed_pixel_count", 0) or 0
            ),
            ctd_legacy_rectangle_rescue_disabled=bool(
                mask_details.get("ctd_legacy_rectangle_rescue_disabled", False)
            ),
            text_free_image_glyph_rescue_count=int(
                mask_details.get("text_free_image_glyph_rescue_count", 0) or 0
            ),
            text_free_image_glyph_rescue_mask_pixel_count=int(
                mask_details.get("text_free_image_glyph_rescue_mask_pixel_count", 0) or 0
            ),
            mask_policy_version=str(mask_details.get("mask_policy_version", "") or ""),
            mask_candidate_source=str(mask_details.get("mask_candidate_source", "") or ""),
            mask_decision=str(mask_details.get("mask_decision", "") or ""),
            mask_reject_reason=str(mask_details.get("mask_reject_reason", "") or ""),
            mask_score_outside_change=float(mask_details.get("mask_score_outside_change", 0.0) or 0.0),
            mask_score_outline_damage=float(mask_details.get("mask_score_outline_damage", 0.0) or 0.0),
            mask_score_residue=float(mask_details.get("mask_score_residue", 0.0) or 0.0),
            mask_score_color_delta=float(mask_details.get("mask_score_color_delta", 0.0) or 0.0),
            ui_panel_mode=str(mask_details.get("ui_panel_mode", "") or ""),
            ui_panel_preview_path=str(mask_details.get("ui_panel_preview_path", "") or ""),
            inpaint_runtime_diagnostics=inpaint_runtime_diagnostics,
        )
        try:
            return export_inpaint_debug_artifacts(
                export_root=export_root,
                archive_bname=archive_bname,
                page_base_name=os.path.splitext(
                    os.path.basename(image_path)
                )[0],
                image=image,
                blocks=blk_list or [],
                export_settings=export_settings,
                raw_mask=raw_mask,
                mask_overlay_mask=mask_overlay_mask,
                cleanup_delta=cleanup_delta,
                metadata=metadata,
                page_output_dir=page_output_dir,
            )
        except Exception:
            logger.warning(
                "Inpaint diagnostic export failed open for %s.",
                os.path.basename(image_path),
                exc_info=True,
            )
            return {}

    def _write_final_render_export(
        self,
        directory: str,
        export_token: str,
        image_path: str,
        image,
        patches,
        viewer_state: dict,
        export_settings: dict[str, object],
        *,
        page_index: int,
        total_pages: int,
        strict_render_symbols: bool = False,
    ) -> tuple[str, str]:
        page_base_name = os.path.splitext(os.path.basename(image_path))[0]
        series_dir = self.main_page.get_reserved_automatic_output_series_dir(
            directory,
            anchor_path=self.main_page.image_files[0] if self.main_page.image_files else image_path,
        )
        if strict_render_symbols:
            apply_strict_render_viewer_state_guard(
                viewer_state or {},
                image_path=image_path,
            )
        renderer = ImageSaveRenderer(image)
        renderer.apply_patches(patches or [])
        renderer.add_state_to_image(viewer_state or {})
        final_rgb = renderer.render_to_image()
        if is_single_archive_mode(export_settings):
            staging_dir = build_archive_staging_dir(series_dir, export_token)
            os.makedirs(staging_dir, exist_ok=True)
            output_path = os.path.join(
                staging_dir,
                build_archive_page_file_name(
                    page_index,
                    total_pages,
                    page_base_name,
                    str(
                        export_settings.get(
                            "resolved_automatic_output_archive_image_format",
                            "png",
                        )
                    ),
                ),
            )
            write_archive_image(
                output_path,
                final_rgb,
                resolved_settings=export_settings,
            )
            return output_path, series_dir

        os.makedirs(series_dir, exist_ok=True)
        output_path = os.path.join(
            series_dir,
            build_output_file_name(
                page_base_name,
                "translated",
                image_path,
                export_settings,
            ),
        )
        output_path = write_output_image(
            output_path,
            final_rgb,
            source_path=image_path,
            resolved_settings=export_settings,
        )
        return output_path, series_dir

    def _ensure_page_state(self, image_path: str) -> dict:
        return self.main_page.image_ctrl.ensure_page_state(image_path)

    def _serialize_rectangles_from_blocks(self, blk_list) -> list[dict]:
        rects: list[dict] = []
        for blk in blk_list or []:
            x1, y1, x2, y2 = blk.xyxy
            rects.append(
                {
                    "rect": (float(x1), float(y1), float(x2 - x1), float(y2 - y1)),
                    "rotation": float(getattr(blk, "angle", 0)),
                    "transform_origin": tuple(blk.tr_origin_point)
                    if getattr(blk, "tr_origin_point", None)
                    else (0.0, 0.0),
                }
            )
        return rects

    def _start_page_summary(self, image_path: str, source_lang: str, target_lang: str) -> None:
        state = self._ensure_page_state(image_path)
        settings_getter = getattr(self, "_settings_page", None)
        settings_page = (
            settings_getter()
            if callable(settings_getter)
            else self.main_page.settings_page
        )
        summary = self.main_page.image_ctrl.reset_processing_summary(
            image_path, run_type=self._current_run_type()
        )
        self.main_page.image_ctrl.update_processing_summary(
            image_path,
            {
                "source_lang": source_lang,
                "target_lang": target_lang,
                "device": resolve_device(settings_page.is_gpu_enabled()),
                "stage_status": summary.get("stage_status", {}),
            },
        )
        state["source_lang"] = source_lang
        state["target_lang"] = target_lang

    def _persist_detect_state(
        self,
        image_path: str,
        blk_list,
        detector_key: str,
        detector_engine: str,
        image,
    ) -> None:
        state = self._ensure_page_state(image_path)
        state["blk_list"] = blk_list
        viewer_state = state.setdefault("viewer_state", {})
        viewer_state["rectangles"] = self._serialize_rectangles_from_blocks(blk_list)
        self.main_page.image_ctrl.update_processing_summary(
            image_path,
            {
                "detector_key": detector_key,
                "detector_engine": detector_engine,
                "block_count": len(blk_list or []),
                "image_shape": list(getattr(image, "shape", []) or []),
            },
        )
        self.main_page.image_ctrl.mark_processing_stage(
            image_path,
            "detect",
            "completed",
            block_count=len(blk_list or []),
        )

    def _persist_ocr_state(
        self,
        image_path: str,
        blk_list,
        ocr_key: str,
        ocr_engine: str,
        device: str,
        quality: dict,
        cache_status: str,
        attempt_count: int,
    ) -> None:
        state = self._ensure_page_state(image_path)
        state["blk_list"] = blk_list
        self.main_page.image_ctrl.update_processing_summary(
            image_path,
            {
                "ocr_key": ocr_key,
                "ocr_engine": ocr_engine,
                "device": device,
                "block_count": len(blk_list or []),
                "ocr_quality_counts": {
                    "non_empty": quality.get("non_empty", 0),
                    "empty": quality.get("empty", 0),
                    "single_char_like": quality.get("single_char_like", 0),
                },
            },
        )
        self.main_page.image_ctrl.mark_processing_stage(
            image_path,
            "ocr",
            "completed",
            cache_status=cache_status,
            attempt_count=attempt_count,
            quality=quality,
        )

    def _persist_translation_state(
        self,
        image_path: str,
        blk_list,
        translator_key: str,
        translator_engine: str,
        cache_status: str,
    ) -> None:
        state = self._ensure_page_state(image_path)
        state["blk_list"] = blk_list
        self.main_page.image_ctrl.update_processing_summary(
            image_path,
            {
                "translator_key": translator_key,
                "translator_engine": translator_engine,
                "block_count": len(blk_list or []),
            },
        )
        self.main_page.image_ctrl.mark_processing_stage(
            image_path,
            "translation",
            "completed",
            cache_status=cache_status,
        )

    def _log_ocr_quality(self, image_path: str, quality: dict, attempt: int) -> None:
        logger.info(
            "ocr quality summary: image=%s attempt=%d blocks=%d non_empty=%d empty=%d single_char_like=%d low_quality=%s reason=%s",
            os.path.basename(image_path),
            attempt,
            quality.get("block_count", 0),
            quality.get("non_empty", 0),
            quality.get("empty", 0),
            quality.get("single_char_like", 0),
            quality.get("low_quality", False),
            quality.get("reason", ""),
        )

    def _publish_source_unit_outcomes(
        self,
        image_path: str,
        blocks: list[Any],
        operation_statuses: Mapping[str, Mapping[str, Any]] | None = None,
        source_blocks: list[Any] | None = None,
        filtered_blocks: list[tuple[Any, str]] | None = None,
        default_status: str | None = None,
        default_reason_code: str | None = None,
    ) -> list[dict[str, Any]]:
        rows, partial = text_block_source_output_rows(
            blocks,
            default_image_path=image_path,
            operation_statuses=operation_statuses,
        )
        mapped_sources = {
            (row.get("source_unit_id"), row.get("source_image_path"))
            for row in rows
            if isinstance(row.get("source_unit_id"), str)
        }
        filtered_outcomes: dict[
            tuple[str, str | None], tuple[str, str]
        ] = {}
        for block, reason_code in list(filtered_blocks or []):
            identity = text_block_identity_map(
                block,
                default_image_path=image_path,
            )
            action = str(getattr(block, "processing_action", "") or "")
            if action == "preserve":
                status = "preserved"
            elif action == "review":
                status = "unjudged"
            else:
                status = "intentionally_skipped"
            observed_reason = str(
                getattr(block, "processing_decision_source", "")
                or reason_code
            )
            for source in identity["source_units"]:
                source_id = source.get("block_id")
                if isinstance(source_id, str) and source_id:
                    filtered_outcomes[(source_id, source.get("image_path"))] = (
                        status,
                        observed_reason,
                    )
        for block in list(source_blocks or []):
            identity = text_block_identity_map(
                block,
                default_image_path=image_path,
            )
            for source in identity["source_units"]:
                source_id = source.get("block_id")
                source_path = source.get("image_path")
                if not isinstance(source_id, str) or not source_id:
                    partial = True
                    continue
                key = (source_id, source_path)
                if key in mapped_sources:
                    continue
                filtered_outcome = filtered_outcomes.get(key)
                operation = (
                    operation_statuses.get(identity.get("output_unit_id"))
                    if isinstance(operation_statuses, Mapping)
                    else None
                )
                action = str(getattr(block, "processing_action", "") or "")
                if filtered_outcome:
                    status, reason_code = filtered_outcome
                elif isinstance(operation, Mapping):
                    status = str(operation.get("status") or "unjudged")
                    reason_code = operation.get("reason_code")
                elif action == "preserve":
                    status = "preserved"
                    reason_code = (
                        str(getattr(block, "processing_decision_source", "") or "")
                        or "processing_action_preserve"
                    )
                elif action == "review":
                    status = "unjudged"
                    reason_code = (
                        str(getattr(block, "processing_decision_source", "") or "")
                        or "review_required"
                    )
                else:
                    status = default_status or "unjudged"
                    reason_code = (
                        default_reason_code
                        or "source_unit_not_in_final_blocks"
                    )
                rows.append(
                    {
                        "source_unit_id": source_id,
                        "source_image_path": source_path,
                        "status": status,
                        "reason_code": reason_code,
                        "output_unit_ids": [],
                        "output_group_ids": [],
                        "output_units": [],
                        "output_relation_status": "unavailable",
                        "output_relation_reason_code": "source_unit_not_in_output",
                        "semantic_quality_status": "unjudged",
                    }
                )
        register = getattr(
            self.main_page,
            "register_batch_source_unit_outcomes",
            None,
        )
        if callable(register):
            try:
                register(
                    image_path,
                    rows,
                    status="partially_observed" if partial else "observed",
                    reason_code=("source_lineage_not_observed" if partial else None),
                )
            except Exception:
                logger.warning(
                    "Could not register source-unit outcomes for %s.",
                    os.path.basename(image_path),
                    exc_info=True,
                )
        return rows

    def batch_process(self, selected_paths: List[str] = None):
        timestamp = build_export_timestamp()
        project_glossary_snapshot = list(
            getattr(self.main_page, "project_glossary", []) or []
        )
        self._export_run_tokens = {}
        reset_output_reservations = getattr(self.main_page, "reset_automatic_output_reservations", None)
        if callable(reset_output_reservations):
            reset_output_reservations()
        self._run_started_at = time.monotonic()
        self._page_started_at = None
        self._progress_image_path = None
        self._recent_page_durations.clear()
        image_list = selected_paths if selected_paths is not None else self.main_page.image_files
        total_images = len(image_list)
        self._emit_benchmark_event("batch_run_start", total_images=total_images)
        pdf_preflight = getattr(
            self.main_page.file_handler, "preflight_for_processing", None
        )
        pdf_count = (
            pdf_preflight(image_list, should_cancel=self._is_cancelled)
            if callable(pdf_preflight)
            else 0
        )
        if pdf_count:
            logger.info("Validated %d PDF-backed pages before batch processing.", pdf_count)
            warnings = self.main_page.file_handler.get_pdf_import_warnings(image_list)
            if warnings:
                pages = ", ".join(str(item["page_number"]) for item in warnings)
                sizes = "; ".join(
                    "{page_number}: {requested_width}×{requested_height} → "
                    "{applied_width}×{applied_height}".format(**item)
                    for item in warnings
                )
                self.main_page.batch_report_ctrl.register_preflight_warning(
                    QCoreApplication.translate(
                        "PdfImport", "PDF import memory limit applied"
                    ),
                    QCoreApplication.translate(
                        "PdfImport", "Pages: {pages}. Requested/applied sizes: {sizes}."
                    ).replace("{pages}", pages).replace("{sizes}", sizes),
                )
        for index, image_path in enumerate(image_list):
            if self._is_cancelled():
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return

            file_on_display = None
            if 0 <= self.main_page.curr_img_idx < len(self.main_page.image_files):
                file_on_display = self.main_page.image_files[self.main_page.curr_img_idx]

            # index, step, total_steps, change_name
            self.emit_progress(index, total_images, 0, 10, True)

            settings_page = self.main_page.settings_page
            export_settings = self._effective_export_settings(settings_page)
            hd_strategy_settings = settings_page.get_hd_strategy_settings()
            hd_strategy = settings_page.ui.value_mappings.get(
                hd_strategy_settings.get("strategy", ""),
                hd_strategy_settings.get("strategy", ""),
            )
            page_state = self._ensure_page_state(image_path)
            source_lang = page_state['source_lang']
            target_lang = page_state['target_lang']
            self._start_page_summary(image_path, source_lang, target_lang)
            self._log_page_start(index, total_images, image_path)
            self._emit_benchmark_event(
                "page_start",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
                source_lang=source_lang,
                target_lang=target_lang,
            )
            page_ocr_metrics = self._ocr_quality_metrics(None)
            page_translation_metrics = self._translation_benchmark_metrics(None)

            target_lang_en = self.main_page.lang_mapping.get(target_lang, None)
            trg_lng_cd = get_language_code(target_lang_en)
            
            base_name = os.path.splitext(os.path.basename(image_path))[0].strip()
            extension = os.path.splitext(image_path)[1]
            directory, archive_bname = resolve_export_directory(
                image_path,
                archive_info=self.main_page.file_handler.archive_info,
                source_records=getattr(self.main_page, "export_source_by_path", {}),
                project_file=getattr(self.main_page, "project_file", None),
                temp_dir=getattr(self.main_page, "temp_dir", None),
            )

            export_token = self._resolve_export_token(directory, timestamp, archive_bname)
            export_root = export_run_root(directory, export_token, archive_bname)
            self.main_page.image_ctrl.update_processing_summary(
                image_path,
                {
                    "export_root": export_root,
                    "export_settings": {
                        "export_raw_text": bool(export_settings.get("export_raw_text", False)),
                        "export_translated_text": bool(export_settings.get("export_translated_text", False)),
                        "export_inpainted_image": bool(export_settings.get("export_inpainted_image", False)),
                        "export_ocr_debug": bool(export_settings.get("export_ocr_debug", False)),
                        "export_detector_overlay": bool(export_settings.get("export_detector_overlay", False)),
                        "export_raw_mask": bool(export_settings.get("export_raw_mask", False)),
                        "export_mask_overlay": bool(export_settings.get("export_mask_overlay", False)),
                        "export_cleanup_mask_delta": bool(export_settings.get("export_cleanup_mask_delta", False)),
                        "export_debug_metadata": bool(export_settings.get("export_debug_metadata", False)),
                    },
                },
            )

            image = None
            blk_list = source_blocks = []
            precomputed_mask_details = None
            raw_mask = mask = inpaint_input_img = inpaint_edit_mask = None
            patches = cleanup_stats = mask_details = None

            def load_page_image():
                loaded_image = self.main_page.image_ctrl.load_image(image_path)
                if loaded_image is None:
                    ensure_path_materialized(image_path)
                    loaded_image = imk.read_image(image_path)
                return loaded_image

            decode_memory_error_type = None
            try:
                image = load_page_image()
            except Exception as decode_error:
                if classify_memory_error(decode_error) != "host":
                    raise
                decode_memory_error_type = type(decode_error).__name__
            if decode_memory_error_type:
                try:
                    width, height = inspect_image_dimensions(image_path)
                    required_bytes = int(
                        width * height * ESTIMATED_PEAK_BYTES_PER_PIXEL / 0.70
                    )
                except Exception:
                    required_bytes = 1
                gc.collect()
                recovery = wait_for_host_memory_headroom(
                    required_bytes,
                    cancel_checker=self._is_cancelled,
                )
                retry_error_type = decode_memory_error_type
                if recovery.ready:
                    try:
                        image = load_page_image()
                    except Exception as error:
                        if classify_memory_error(error) != "host":
                            raise
                        retry_error_type = type(error).__name__
                    else:
                        retry_error_type = None
                if retry_error_type:
                    failure_reason = (
                        "Host memory remained insufficient while decoding this page."
                    )
                    self.main_page.image_ctrl.update_processing_summary(
                        image_path,
                        {
                            "last_failure_reason": failure_reason,
                            "last_failure_kind": "host-memory",
                        },
                    )
                    self.main_page.image_ctrl.mark_processing_stage(
                        image_path,
                        "decode",
                        "failed",
                        reason=failure_reason,
                    )
                    self._publish_source_unit_outcomes(
                        image_path,
                        [],
                        default_status="failed",
                        default_reason_code="host_memory_decode_failed",
                    )
                    self._emit_benchmark_event(
                        "page_failed",
                        image_path=image_path,
                        image_index=index,
                        total_images=total_images,
                        failed_stage="decode",
                        reason=failure_reason,
                        memory_error_kind="host",
                        memory_error_type=retry_error_type,
                        memory_retry_count=int(recovery.ready),
                        memory_wait_checks=recovery.checks,
                        memory_wait_seconds=round(recovery.waited_seconds, 3),
                        memory_required_bytes=required_bytes,
                        memory_headroom_bytes=recovery.snapshot.admission_available_bytes,
                    )
                    raise MemoryError(failure_reason) from None
                self._emit_benchmark_event(
                    "decode_memory_retry",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    memory_retry_count=1,
                    memory_wait_checks=recovery.checks,
                    memory_wait_seconds=round(recovery.waited_seconds, 3),
                    memory_required_bytes=required_bytes,
                    memory_headroom_bytes=recovery.snapshot.admission_available_bytes,
                )

            # skip UI-skipped images
            if page_state.get('skip', False):
                self.skip_save(directory, export_token, base_name, extension, archive_bname, image)
                self.log_skipped_image(directory, export_token, image_path, "User-skipped")
                continue

            # Text Block Detection
            self.emit_progress(index, total_images, 1, 10, False)
            if self._is_cancelled():
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return
            self._emit_benchmark_event(
                "detect_start",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
            )

            # Use the shared block detector from the handler
            if self.block_detection.block_detector_cache is None:
                self.block_detection.block_detector_cache = TextBlockDetector(settings_page)
            
            blk_list = self.block_detection.block_detector_cache.detect(image)
            source_blocks = list(blk_list or [])
            for block in source_blocks:
                text_block_identity_map(
                    block,
                    default_image_path=image_path,
                )
            if source_blocks:
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    default_status="unjudged",
                    default_reason_code="operation_not_observed",
                )
            rejected_empty_blocks = []
            embedded_ui_blocks = []
            operation_statuses: dict[str, dict[str, Any]] = {}
            precomputed_mask_details = self.block_detection.block_detector_cache.last_mask_details
            detector_key = self.block_detection.block_detector_cache.detector or settings_page.get_tool_selection('detector') or 'RT-DETR-v2'
            detector_engine = self.block_detection.block_detector_cache.last_engine_name or ""
            detector_device = self.block_detection.block_detector_cache.last_device or resolve_device(
                settings_page.is_gpu_enabled(), backend='onnx'
            )
            source_lang_english = self.main_page.lang_mapping.get(source_lang, source_lang)
            rtl = source_lang_english == 'Japanese'
            if blk_list:
                get_best_render_area(blk_list, image)
                blk_list = sort_blk_list(blk_list, rtl)
                self._persist_detect_state(
                    image_path,
                    blk_list,
                    detector_key,
                    detector_engine,
                    image,
                )
                self._emit_benchmark_event(
                    "detect_end",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(blk_list or []),
                    detector_key=detector_key,
                    detector_engine=detector_engine,
                )
                detector_overlay_path = self._write_detector_overlay_debug_image(
                    export_root=export_root,
                    archive_bname=archive_bname,
                    image_path=image_path,
                    image=image,
                    blk_list=blk_list,
                    export_settings=export_settings,
                )
                self._maybe_emit_preview_image(
                    index=index,
                    total=total_images,
                    image_path=image_path,
                    stage_key="detector_overlay",
                    stage_label="텍스트 감지",
                    export_settings=export_settings,
                    preferred_path=detector_overlay_path,
                )
            else:
                self._emit_benchmark_event(
                    "detect_end",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=0,
                    detector_key=detector_key,
                    detector_engine=detector_engine,
                )

            self.emit_progress(index, total_images, 2, 10, False)
            if self._is_cancelled():
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    default_status="unjudged",
                    default_reason_code="run_cancelled_before_ocr",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return

            if blk_list:
                self._emit_benchmark_event(
                    "ocr_start",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(blk_list or []),
                )
                # Get ocr cache key for batch processing
                ocr_model = settings_page.get_tool_selection('ocr')
                device = resolve_device(settings_page.is_gpu_enabled())
                cache_key = self.cache_manager._get_ocr_cache_key(
                    image,
                    source_lang,
                    ocr_model,
                    device,
                    resolved_ocr_model=resolve_ocr_engine(
                        ocr_model,
                        source_lang_english,
                    ),
                )
                try:
                    cache_status = "miss"
                    attempt_count = 0
                    ocr_page_profile: dict = {}
                    # Runtime startup for local OCR can fail here (e.g. missing Docker image).
                    # Keep it inside the per-page OCR error path so the batch report captures it.
                    self.ocr_handler.ocr.initialize(self.main_page, source_lang)
                    if self.cache_manager._can_serve_all_blocks_from_ocr_cache(cache_key, blk_list):
                        cache_status = "hit"
                        logger.info("ocr cache hit: using cached OCR for %d blocks", len(blk_list))
                        self.cache_manager._apply_cached_ocr_to_blocks(cache_key, blk_list)
                        apply_ocr_result_dictionary(
                            blk_list,
                            settings_page.get_ocr_result_dictionary_rules(),
                        )
                        attempt_count = 1
                    else:
                        logger.info("ocr cache miss: running OCR for %d blocks", len(blk_list))
                        self.ocr_handler.ocr.process(image, blk_list)
                        ocr_page_profile = dict(getattr(self.ocr_handler.ocr, "last_page_profile", {}) or {})
                        apply_ocr_result_dictionary(
                            blk_list,
                            settings_page.get_ocr_result_dictionary_rules(),
                        )
                        self.cache_manager._cache_ocr_results(cache_key, blk_list)
                        cache_status = "refreshed"
                        attempt_count = 1

                    quality = summarize_ocr_quality(blk_list)
                    self._log_ocr_quality(image_path, quality, attempt_count)

                    if (
                        quality.get("low_quality", False)
                        and int(quality.get("non_empty", 0) or 0) > 0
                        and not all_empty_blocks_are_rejected(blk_list)
                    ):
                        attempt_count += 1
                        logger.info(
                            "ocr quality gate triggered retry for %s: %s",
                            os.path.basename(image_path),
                            quality.get("reason", ""),
                        )
                        for blk in blk_list:
                            blk.text = ""
                        self.ocr_handler.ocr.process(image, blk_list)
                        ocr_page_profile = dict(getattr(self.ocr_handler.ocr, "last_page_profile", {}) or {})
                        apply_ocr_result_dictionary(
                            blk_list,
                            settings_page.get_ocr_result_dictionary_rules(),
                        )
                        self.cache_manager._cache_ocr_results(cache_key, blk_list)
                        quality = summarize_ocr_quality(blk_list)
                        self._log_ocr_quality(image_path, quality, attempt_count)
                        cache_status = "refreshed"

                    self.ocr_handler.ocr.release_managed_batch_model()
                    blk_list, rejected_empty_blocks = drop_rejected_empty_ocr_blocks(blk_list)
                    if rejected_empty_blocks:
                        logger.info(
                            "Dropped %d rejected empty OCR block(s) before inpaint for %s.",
                            len(rejected_empty_blocks),
                            os.path.basename(image_path),
                        )
                        quality = summarize_ocr_quality(blk_list)
                        self._emit_benchmark_event(
                            "ocr_rejected_empty_blocks_dropped",
                            image_path=image_path,
                            image_index=index,
                            total_images=total_images,
                            dropped_block_count=len(rejected_empty_blocks),
                            remaining_block_count=len(blk_list or []),
                        )

                    blk_list, embedded_ui_blocks = drop_embedded_ui_ocr_blocks(blk_list, image.shape)
                    if embedded_ui_blocks:
                        logger.info(
                            "Dropped %d embedded UI OCR block(s) before inpaint for %s.",
                            len(embedded_ui_blocks),
                            os.path.basename(image_path),
                        )
                        quality = summarize_ocr_quality(blk_list)
                        self._emit_benchmark_event(
                            "ocr_embedded_ui_blocks_dropped",
                            image_path=image_path,
                            image_index=index,
                            total_images=total_images,
                            dropped_block_count=len(embedded_ui_blocks),
                            remaining_block_count=len(blk_list or []),
                        )

                    finalize_ocr_processing_contracts(
                        [
                            *blk_list,
                            *rejected_empty_blocks,
                            *embedded_ui_blocks,
                        ]
                    )

                    if not blk_list or int(quality.get("non_empty", 0) or 0) <= 0:
                        blk_list = []
                        page_state = self._ensure_page_state(image_path)
                        page_state["blk_list"] = []
                        page_state.setdefault("viewer_state", {})["rectangles"] = []
                        self.main_page.image_ctrl.mark_processing_stage(
                            image_path,
                            "ocr",
                            "completed",
                            reason="no_text_detected",
                            quality=quality,
                            cache_status=cache_status,
                            attempt_count=attempt_count,
                        )
                        page_ocr_metrics = self._ocr_quality_metrics(quality)
                        self._emit_benchmark_event(
                            "ocr_end",
                            image_path=image_path,
                            image_index=index,
                            total_images=total_images,
                            block_count=0,
                            ocr_model=ocr_model,
                            ocr_engine=self.ocr_handler.ocr.last_engine_name or "",
                            cache_status=cache_status,
                            attempt_count=attempt_count,
                            skip_reason="no_text_detected",
                            **page_ocr_metrics,
                        )
                        self.main_page.image_ctrl.mark_processing_stage(
                            image_path,
                            "inpaint",
                            "skipped",
                            reason="no_text_detected",
                        )
                        self.main_page.image_ctrl.mark_processing_stage(
                            image_path,
                            "translation",
                            "skipped",
                            reason="no_text_detected",
                        )
                        self.main_page.image_ctrl.mark_processing_stage(
                            image_path,
                            "render",
                            "completed",
                            text_item_count=0,
                            reason="no_text_detected",
                        )
                        page_state.setdefault("viewer_state", {}).update(
                            {"text_items_state": [], "push_to_stack": True}
                        )
                        self.main_page.image_ctrl.mark_processing_stage(
                            image_path,
                            "pipeline",
                            "completed",
                            reason="no_text_detected",
                        )
                        self.main_page.render_state_ready.emit(image_path)
                        final_output_path, final_output_root = self._write_final_render_export(
                            directory,
                            export_token,
                            image_path,
                            image,
                            [],
                            page_state.get("viewer_state", {}),
                            export_settings,
                            page_index=index,
                            total_pages=total_images,
                            strict_render_symbols=should_use_strict_render_symbols(trg_lng_cd),
                        )
                        self.main_page.register_batch_output(image_path, final_output_path)
                        self._publish_source_unit_outcomes(
                            image_path,
                            [],
                            source_blocks=source_blocks,
                            filtered_blocks=[
                                *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                                *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                            ],
                        )
                        self.main_page.image_ctrl.update_processing_summary(
                            image_path,
                            {
                                "translated_image_path": final_output_path,
                                "translated_page_image_path": final_output_path,
                                "export_root": final_output_root,
                                "skip_reason": "no_text_detected",
                            },
                        )
                        self._emit_benchmark_event(
                            "page_done",
                            image_path=image_path,
                            image_index=index,
                            total_images=total_images,
                            block_count=0,
                            patch_count=0,
                            skip_reason="no_text_detected",
                            **page_ocr_metrics,
                        )
                        self._log_page_done(
                            index,
                            total_images,
                            image_path,
                            preview_path=final_output_path,
                        )
                        self.emit_progress(index, total_images, 10, 10, False)
                        continue

                    if quality.get("low_quality", False):
                        err_msg = quality.get("reason") or self.main_page.tr("OCR quality too low after retry.")
                        self.main_page.image_ctrl.update_processing_summary(
                            image_path,
                            {
                                "ocr_quality_counts": {
                                    "non_empty": quality.get("non_empty", 0),
                                    "empty": quality.get("empty", 0),
                                    "single_char_like": quality.get("single_char_like", 0),
                                },
                                "last_failure_reason": err_msg,
                            },
                        )
                        self.main_page.image_ctrl.mark_processing_stage(
                            image_path,
                            "ocr",
                            "failed",
                            reason=err_msg,
                            quality=quality,
                            cache_status=cache_status,
                            attempt_count=attempt_count,
                        )
                        raise RuntimeError(err_msg)

                    self._persist_ocr_state(
                        image_path,
                        blk_list,
                        ocr_model,
                        self.ocr_handler.ocr.last_engine_name or "",
                        device,
                        quality,
                        cache_status,
                        attempt_count,
                    )
                    page_ocr_metrics = self._ocr_quality_metrics(quality)
                    self._emit_benchmark_event(
                        "ocr_end",
                        image_path=image_path,
                        image_index=index,
                        total_images=total_images,
                        block_count=len(blk_list or []),
                        ocr_model=ocr_model,
                        ocr_engine=self.ocr_handler.ocr.last_engine_name or "",
                        cache_status=cache_status,
                        attempt_count=attempt_count,
                        ocr_page_profile=ocr_page_profile,
                        **page_ocr_metrics,
                    )
                    if self._benchmark_stage_ceiling() == "ocr":
                        self._publish_source_unit_outcomes(
                            image_path,
                            [],
                            source_blocks=source_blocks,
                            filtered_blocks=[
                                *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                                *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                            ],
                            default_status="unjudged",
                            default_reason_code="translation_not_observed",
                        )
                        self.main_page.image_ctrl.update_processing_summary(
                            image_path,
                            {
                                "benchmark_stage_ceiling": "ocr",
                            },
                        )
                        self._emit_benchmark_event(
                            "page_done",
                            image_path=image_path,
                            image_index=index,
                            total_images=total_images,
                            block_count=len(blk_list or []),
                            patch_count=0,
                            stage_ceiling="ocr",
                        )
                        self._log_page_done(
                            index,
                            total_images,
                            image_path,
                        )
                        self.emit_progress(index, total_images, 10, 10, False)
                        continue
                    
                except OperationCancelledError:
                    self._publish_source_unit_outcomes(
                        image_path,
                        [],
                        source_blocks=source_blocks,
                        filtered_blocks=[
                            *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                            *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                        ],
                        default_status="unjudged",
                        default_reason_code="ocr_cancelled_before_unit_outcome",
                    )
                    self._emit_benchmark_event(
                        "batch_run_cancelled",
                        image_path=image_path,
                        image_index=index,
                        total_images=total_images,
                    )
                    return
                except Exception as e:
                    # if it's a connection/network error, give a short message
                    if isinstance(e, requests.exceptions.ConnectionError):
                        err_msg = QCoreApplication.translate("Messages", "Unable to connect to the server.\nPlease check your internet connection.")
                    # if it's an HTTPError, try to pull the "error_description" field
                    elif isinstance(e, requests.exceptions.HTTPError):
                        status_code = e.response.status_code if e.response is not None else 500
                        if status_code >= 500:
                            err_msg = Messages.get_server_error_text(status_code, context='ocr')
                        else:
                            try:
                                err_json = e.response.json()
                                if "detail" in err_json and isinstance(err_json["detail"], dict):
                                    err_msg = err_json["detail"].get("error_description", str(e))
                                else:
                                    err_msg = err_json.get("error_description", str(e))
                            except Exception:
                                err_msg = str(e)
                    else:
                        err_msg = str(e)

                    logger.exception(f"OCR processing failed: {err_msg}")
                    self._publish_source_unit_outcomes(
                        image_path,
                        [],
                        source_blocks=source_blocks,
                        filtered_blocks=[
                            *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                            *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                        ],
                        default_status="failed",
                        default_reason_code="ocr_failed",
                    )
                    self._emit_benchmark_event(
                        "page_failed",
                        image_path=image_path,
                        image_index=index,
                        total_images=total_images,
                        failed_stage="ocr",
                        reason=err_msg,
                        ocr_page_profile=ocr_page_profile,
                        **page_ocr_metrics,
                    )
                    self.main_page.image_ctrl.mark_processing_stage(
                        image_path,
                        "ocr",
                        "failed",
                        reason=err_msg,
                    )
                    reason = f"OCR: {err_msg}"
                    full_traceback = traceback.format_exc()
                    self.skip_save(directory, export_token, base_name, extension, archive_bname, image)
                    self.main_page.image_skipped.emit(image_path, "OCR", err_msg)
                    self.log_skipped_image(directory, export_token, image_path, reason, full_traceback)
                    continue
            else:
                page_state = self._ensure_page_state(image_path)
                page_state["blk_list"] = []
                page_state.setdefault("viewer_state", {})["rectangles"] = []
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "detect",
                    "completed",
                    reason="No text blocks detected.",
                    block_count=0,
                )
                self._write_inpaint_debug_exports(
                    export_root=export_root,
                    archive_bname=archive_bname,
                    image_path=image_path,
                    image=image,
                    blk_list=[],
                    export_settings=export_settings,
                    raw_mask=None,
                    final_mask=None,
                    detector_key=detector_key,
                    detector_engine=detector_engine,
                    detector_device=detector_device,
                    inpainter_key=settings_page.get_tool_selection('inpainter'),
                    hd_strategy=hd_strategy,
                    cleanup_stats={"applied": False, "component_count": 0, "block_count": 0},
                    mask_details={
                        "mask_refiner": settings_page.get_mask_refiner_settings().get("mask_refiner", "legacy_bbox"),
                        "mask_inpaint_mode": settings_page.get_mask_refiner_settings().get("mask_inpaint_mode", "rtdetr_legacy_bbox_source_lama"),
                    },
                    inpainter_backend=get_inpainter_runtime(settings_page)["backend"],
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "ocr",
                    "skipped",
                    reason="no_text_detected",
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "inpaint",
                    "skipped",
                    reason="no_text_detected",
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "translation",
                    "skipped",
                    reason="no_text_detected",
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "render",
                    "completed",
                    text_item_count=0,
                    reason="no_text_detected",
                )
                page_state.setdefault("viewer_state", {}).update(
                    {"text_items_state": [], "push_to_stack": True}
                )
                page_state["blk_list"] = []
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "pipeline",
                    "completed",
                    reason="no_text_detected",
                )
                self.main_page.render_state_ready.emit(image_path)
                final_output_path, final_output_root = self._write_final_render_export(
                    directory,
                    export_token,
                    image_path,
                    image,
                    [],
                    page_state.get("viewer_state", {}),
                    export_settings,
                    page_index=index,
                    total_pages=total_images,
                    strict_render_symbols=should_use_strict_render_symbols(trg_lng_cd),
                )
                self.main_page.register_batch_output(image_path, final_output_path)
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                )
                self.main_page.image_ctrl.update_processing_summary(
                    image_path,
                    {
                        "translated_image_path": final_output_path,
                        "translated_page_image_path": final_output_path,
                        "export_root": final_output_root,
                        "skip_reason": "no_text_detected",
                    },
                )
                self._emit_benchmark_event(
                    "page_done",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=0,
                    patch_count=0,
                    skip_reason="no_text_detected",
                    **page_ocr_metrics,
                )
                self._log_page_done(
                    index,
                    total_images,
                    image_path,
                    preview_path=final_output_path,
                )
                self.emit_progress(index, total_images, 10, 10, False)
                continue

            self.emit_progress(index, total_images, 3, 10, False)
            if self._is_cancelled():
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="run_cancelled_before_unit_outcome",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return
            self._emit_benchmark_event(
                "inpaint_start",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(blk_list or []),
            )

            try:
                # Clean Image of text

                # Use the shared inpainter from the handler only when at least
                # one block is explicitly routed to destructive processing.
                runtime = get_inpainter_runtime(settings_page)
                inpainter_key = runtime["key"]
                inpainter_backend = runtime["backend"]
                inpaint_blocks, protected_inpaint_blocks = (
                    split_inpaint_protected_ocr_blocks(blk_list)
                )
                if inpaint_blocks:
                    config = get_config(settings_page)
                    logger.info(
                        "pre-inpaint: generating mask "
                        "(blk_list=%d blocks, protected=%d)",
                        len(inpaint_blocks),
                        len(protected_inpaint_blocks),
                    )
                    t0 = time.time()
                    mask_settings = settings_page.get_mask_refiner_settings()
                    mask_details = generate_mask(
                        image,
                        inpaint_blocks,
                        settings=mask_settings,
                        return_details=True,
                        precomputed_mask_details=precomputed_mask_details,
                    )
                    if protected_inpaint_blocks:
                        mask_details[
                            "inpaint_protected_block_count"
                        ] = len(protected_inpaint_blocks)
                        mask_details["inpaint_protected_reasons"] = [
                            getattr(
                                block,
                                "_inpaint_protected_reason",
                                "",
                            )
                            for block in protected_inpaint_blocks
                        ]
                    mask = mask_details["final_mask"]
                    raw_mask = mask_details["raw_mask"]
                    t1 = time.time()
                    logger.info(
                        "pre-inpaint: mask generated in %.2fs "
                        "(mask shape=%s, refiner=%s backend=%s)",
                        t1 - t0,
                        getattr(mask, "shape", None),
                        mask_details.get("mask_refiner"),
                        mask_details.get("refiner_backend"),
                    )

                    self.emit_progress(index, total_images, 4, 10, False)
                    if self._is_cancelled():
                        self._publish_source_unit_outcomes(
                            image_path,
                            [],
                            source_blocks=source_blocks,
                            filtered_blocks=[
                                *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                                *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                            ],
                            default_status="unjudged",
                            default_reason_code="inpaint_cancelled_before_unit_outcome",
                        )
                        return

                    inpaint_input_img = self.inpainting.inpaint_with_blocks(
                        image,
                        mask,
                        inpaint_blocks,
                        config=config,
                        raw_source_mask=raw_mask,
                        positive_claim_raw_mask=mask_details.get(
                            "positive_claim_raw_mask"
                        ),
                        protected_corner_mask=mask_details.get(
                            "protected_corner_mask"
                        ),
                        protect_mask=mask_details.get("protect_mask"),
                    )
                    inpaint_input_img = imk.convert_scale_abs(
                        inpaint_input_img
                    )
                    inpaint_edit_mask = getattr(
                        self.inpainting,
                        "last_inpaint_edit_mask",
                        None,
                    )
                    if inpaint_edit_mask is not None:
                        mask = np.where(
                            (mask > 0) | (inpaint_edit_mask > 0),
                            255,
                            0,
                        ).astype(np.uint8)
                    cleanup_stats = {
                        "autonomous_residue_cleanup": "disabled",
                        "routing_evidence_block_count": len(
                            tuple(
                                getattr(
                                    self.inpainting,
                                    "last_inpaint_evidence",
                                    (),
                                )
                                or ()
                            )
                        ),
                    }
                    self._report_residue_cleanup(
                        index=index,
                        total=total_images,
                        image_path=image_path,
                        cleanup_stats=cleanup_stats,
                    )
                    (
                        inpaint_input_img,
                        mask,
                        cleanup_stats,
                    ) = apply_duplicate_bubble_inner_fill(
                        inpaint_input_img,
                        mask,
                        mask_details,
                        cleanup_stats,
                    )
                    mask = exclude_protected_pixels(
                        mask,
                        image.shape,
                        mask_details.get("protect_mask"),
                        mask_details.get("protected_corner_mask"),
                    )
                    inpaint_input_img = composite_with_edit_mask(
                        image,
                        inpaint_input_img,
                        mask,
                    )
                    self.inpainting.last_inpaint_evidence = ()
                else:
                    raw_mask = np.zeros(
                        image.shape[:2],
                        dtype=np.uint8,
                    )
                    mask = raw_mask.copy()
                    mask_details = {
                        "raw_mask": raw_mask,
                        "final_mask": mask,
                        "processing_action_skipped": True,
                        "inpaint_protected_block_count": len(
                            protected_inpaint_blocks
                        ),
                        "inpaint_protected_reasons": [
                            getattr(
                                block,
                                "_inpaint_protected_reason",
                                "",
                            )
                            for block in protected_inpaint_blocks
                        ],
                    }
                    cleanup_stats = {
                        "applied": False,
                        "component_count": 0,
                        "block_count": 0,
                        "reason": "no_translate_inpaint_blocks",
                    }
                    inpaint_input_img = np.ascontiguousarray(
                        image.copy(),
                        dtype=np.uint8,
                    )
                    self.emit_progress(index, total_images, 4, 10, False)

                patches = self.inpainting.get_inpainted_patches(mask, inpaint_input_img)
                self.main_page.patches_processed.emit(patches, image_path)

                cleaned_output_path = self._write_inpainted_debug_image(
                    export_root=export_root,
                    archive_bname=archive_bname,
                    image_path=image_path,
                    cleaned_image=inpaint_input_img,
                    export_settings=export_settings,
                )
                self.main_page.image_ctrl.update_processing_summary(
                    image_path,
                    {"cleaned_image_path": cleaned_output_path},
                )
                self.main_page.image_ctrl.update_processing_summary(
                    image_path,
                    {
                        "inpainter": settings_page.get_tool_selection('inpainter'),
                        "hd_strategy": hd_strategy,
                        "cleanup_applied": bool(cleanup_stats.get("applied", False)),
                        "cleanup_component_count": int(cleanup_stats.get("component_count", 0) or 0),
                        "cleanup_block_count": int(cleanup_stats.get("block_count", 0) or 0),
                    },
                )
                debug_paths = self._write_inpaint_debug_exports(
                    export_root=export_root,
                    archive_bname=archive_bname,
                    image_path=image_path,
                    image=image,
                    blk_list=blk_list,
                    export_settings=export_settings,
                    raw_mask=raw_mask,
                    final_mask=mask,
                    detector_key=detector_key,
                    detector_engine=detector_engine,
                    detector_device=detector_device,
                    inpainter_key=inpainter_key,
                    hd_strategy=hd_strategy,
                    cleanup_stats=cleanup_stats,
                    mask_details=mask_details,
                    inpainter_backend=inpainter_backend,
                )
                self._maybe_emit_preview_image(
                    index=index,
                    total=total_images,
                    image_path=image_path,
                    stage_key="raw_mask",
                    stage_label="원본 마스크",
                    export_settings=export_settings,
                    preferred_path=debug_paths.get("raw_mask", ""),
                )
                self._maybe_emit_preview_image(
                    index=index,
                    total=total_images,
                    image_path=image_path,
                    stage_key="mask_overlay",
                    stage_label="마스크 오버레이",
                    export_settings=export_settings,
                    preferred_path=debug_paths.get("mask_overlay", ""),
                )
                self._maybe_emit_preview_image(
                    index=index,
                    total=total_images,
                    image_path=image_path,
                    stage_key="cleanup_delta",
                    stage_label="정리 마스크 변화량",
                    export_settings=export_settings,
                    preferred_path=debug_paths.get("cleanup_delta", ""),
                )
                self._maybe_emit_preview_image(
                    index=index,
                    total=total_images,
                    image_path=image_path,
                    stage_key="inpainted_image",
                    stage_label="인페인트 결과",
                    export_settings=export_settings,
                    preferred_path=cleaned_output_path,
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "inpaint",
                    "completed",
                    patch_count=len(patches or []),
                )
                self._emit_benchmark_event(
                    "inpaint_end",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(blk_list or []),
                    patch_count=len(patches or []),
                )
            except OperationCancelledError:
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="inpaint_cancelled_before_unit_outcome",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return
            except Exception as e:
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="failed",
                    default_reason_code="inpaint_failed",
                )
                self._handle_legacy_inpaint_failure(
                    index=index,
                    total_images=total_images,
                    image_path=image_path,
                    directory=directory,
                    export_token=export_token,
                    base_name=base_name,
                    extension=extension,
                    archive_bname=archive_bname,
                    image=image,
                    error=e,
                    page_ocr_metrics=page_ocr_metrics,
                    page_translation_metrics=page_translation_metrics,
                )
                continue

            self.emit_progress(index, total_images, 5, 10, False)
            if self._is_cancelled():
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="translation_not_observed",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return

            # Get Translations/ Export if selected
            extra_context = settings_page.get_llm_settings()['extra_context']
            translator_key = settings_page.get_tool_selection('translator')
            translation_blocks = select_translate_inpaint_blocks(blk_list)
            translator = None
            translator_engine = ""
            self._report_runtime_progress(
                phase="pipeline",
                service="gemma" if "gemma" in str(translator_key).lower() else "batch",
                status="running",
                step_key="translation",
                stage_name="translation",
                message=f"{index + 1}/{total_images} 페이지 번역 중...",
                page_index=index,
                page_total=total_images,
                image_name=os.path.basename(image_path),
            )
            self._emit_benchmark_event(
                "translate_start",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(translation_blocks),
                preserved_or_review_block_count=(
                    len(blk_list or []) - len(translation_blocks)
                ),
                translator_key=translator_key,
            )
            
            try:
                if translation_blocks:
                    translator = Translator(
                        self.main_page,
                        source_lang,
                        target_lang,
                        project_glossary=project_glossary_snapshot,
                    )
                    project_glossary = translator.project_glossary
                    translator_engine = (
                        translator.engine.__class__.__name__
                    )
                    try:
                        _, translation_cache_status = translator.translate_with_cache_manager(
                            translation_blocks,
                            image,
                            extra_context,
                            self.cache_manager,
                            project_glossary=project_glossary,
                        )
                    finally:
                        translator.release_managed_batch_model()
                    apply_translation_result_dictionary(
                        translation_blocks,
                        settings_page.get_translation_result_dictionary_rules(),
                    )
                    logger.info(
                        "Translation completed for %d actionable blocks: "
                        "cache_status=%s",
                        len(translation_blocks),
                        translation_cache_status,
                    )
                    page_translation_metrics = (
                        self._translation_benchmark_metrics(translator)
                    )
                    self._persist_translation_state(
                        image_path,
                        blk_list,
                        translator_key,
                        translator_engine,
                        translation_cache_status,
                    )
                else:
                    translation_cache_status = "processing-action-skipped"
                    page_translation_metrics = {}
                    self.main_page.image_ctrl.mark_processing_stage(
                        image_path,
                        "translation",
                        "skipped",
                        reason="no_translate_inpaint_blocks",
                    )
                self._emit_benchmark_event(
                    "translate_end",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(translation_blocks),
                    preserved_or_review_block_count=(
                        len(blk_list or []) - len(translation_blocks)
                    ),
                    translator_key=translator_key,
                    translator_engine=translator_engine,
                    cache_status=translation_cache_status,
                    **page_translation_metrics,
                )
            except OperationCancelledError:
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="translation_cancelled_before_unit_outcome",
                )
                self._emit_benchmark_event(
                    "batch_run_cancelled",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                )
                return
            except Exception as e:
                # if it's a connection/network error, give a short message
                if isinstance(e, requests.exceptions.ConnectionError):
                    err_msg = QCoreApplication.translate("Messages", "Unable to connect to the server.\nPlease check your internet connection.")
                # if it's an HTTPError, try to pull the "error_description" field
                elif isinstance(e, requests.exceptions.HTTPError):
                    status_code = e.response.status_code if e.response is not None else 500
                    if status_code >= 500:
                        err_msg = Messages.get_server_error_text(status_code, context='translation')
                    else:
                        try:
                            err_json = e.response.json()
                            if "detail" in err_json and isinstance(err_json["detail"], dict):
                                err_msg = err_json["detail"].get("error_description", str(e))
                            else:
                                err_msg = err_json.get("error_description", str(e))
                        except Exception:
                            err_msg = str(e)
                else:
                    err_msg = str(e)

                logger.exception(f"Translation failed: {err_msg}")
                page_translation_metrics = self._translation_benchmark_metrics(translator)
                failed_operations = {}
                for block in translation_blocks:
                    output_id = text_block_identity_map(
                        block,
                        default_image_path=image_path,
                    ).get("output_unit_id")
                    if output_id:
                        failed_operations[output_id] = {
                            "status": "failed",
                            "reason_code": "translation_failed",
                        }
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    operation_statuses=failed_operations,
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="translation_failure_without_unit_attribution",
                )
                self._emit_benchmark_event(
                    "page_failed",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    failed_stage="translation",
                    reason=err_msg,
                    **page_translation_metrics,
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "translation",
                    "failed",
                    reason=err_msg,
                )
                reason = f"Translator: {err_msg}"
                full_traceback = traceback.format_exc()
                self.skip_save(directory, export_token, base_name, extension, archive_bname, image)
                self.main_page.image_skipped.emit(image_path, "Translator", err_msg)
                self.log_skipped_image(directory, export_token, image_path, reason, full_traceback)
                continue

            if self._is_cancelled():
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="run_cancelled_before_unit_outcome",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return

            entire_raw_text = get_raw_text(translation_blocks)
            entire_translated_text = get_raw_translation(
                translation_blocks
            )

            # Parse JSON strings and check if they're empty objects or invalid
            try:
                raw_text_obj = json.loads(entire_raw_text)
                translated_text_obj = json.loads(entire_translated_text)
                
                if translation_blocks and (
                    (not raw_text_obj) or (not translated_text_obj)
                ):
                    self._publish_source_unit_outcomes(
                        image_path,
                        [],
                        source_blocks=source_blocks,
                        filtered_blocks=[
                            *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                            *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                        ],
                        default_status="failed",
                        default_reason_code="translation_output_invalid",
                    )
                    self._emit_benchmark_event(
                        "page_failed",
                        image_path=image_path,
                        image_index=index,
                        total_images=total_images,
                        failed_stage="translation",
                        reason="Translator returned empty JSON.",
                        **page_translation_metrics,
                    )
                    self.main_page.image_ctrl.mark_processing_stage(
                        image_path,
                        "translation",
                        "failed",
                        reason="Translator returned empty JSON.",
                    )
                    self.skip_save(directory, export_token, base_name, extension, archive_bname, image)
                    self.main_page.image_skipped.emit(image_path, "Translator", "")
                    self.log_skipped_image(directory, export_token, image_path, "Translator: empty JSON")
                    continue
            except json.JSONDecodeError as e:
                # Handle invalid JSON
                error_message = str(e)
                reason = f"Translator: JSONDecodeError: {error_message}"
                logger.exception(reason)
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="failed",
                    default_reason_code="translation_output_invalid",
                )
                self._emit_benchmark_event(
                    "page_failed",
                    image_path=image_path,
                    image_index=index,
                    total_images=total_images,
                    failed_stage="translation",
                    reason=error_message,
                    **page_translation_metrics,
                )
                self.main_page.image_ctrl.mark_processing_stage(
                    image_path,
                    "translation",
                    "failed",
                    reason=error_message,
                )
                full_traceback = traceback.format_exc()
                self.skip_save(directory, export_token, base_name, extension, archive_bname, image)
                self.main_page.image_skipped.emit(image_path, "Translator", error_message)
                self.log_skipped_image(directory, export_token, image_path, reason, full_traceback)
                continue

            for block in translation_blocks:
                output_id = text_block_identity_map(
                    block,
                    default_image_path=image_path,
                ).get("output_unit_id")
                if not output_id:
                    continue
                translated_value = getattr(block, "translation", "") or getattr(
                    block,
                    "rich_text",
                    "",
                )
                has_translation = (
                    any(str(value or "").strip() for value in translated_value)
                    if isinstance(translated_value, (list, tuple))
                    else bool(str(translated_value or "").strip())
                )
                operation_statuses[output_id] = {
                    "status": "translated" if has_translation else "failed",
                    "reason_code": None if has_translation else "translation_output_missing",
                }

            self._write_json_exports(
                directory,
                export_token,
                archive_bname,
                image_path,
                image,
                blk_list,
                page_state,
                source_lang,
                export_settings,
            )

            self.emit_progress(index, total_images, 7, 10, False)
            if self._is_cancelled():
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    operation_statuses=operation_statuses,
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="run_cancelled_before_render",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return

            # Text Rendering
            self._emit_benchmark_event(
                "render_start",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(blk_list or []),
            )
            render_settings = self.main_page.render_settings()
            upper_case = render_settings.upper_case
            outline = render_settings.outline
            format_translations(
                translation_blocks,
                trg_lng_cd,
                upper_case=upper_case,
            )
            get_best_render_area(
                translation_blocks,
                image,
                inpaint_input_img,
                auto_max_font_profile=getattr(render_settings, "auto_max_font_profile", "current"),
            )

            font = render_settings.font_family
            setting_font_color = QColor(render_settings.color)

            max_font_size = render_settings.max_font_size
            min_font_size = render_settings.min_font_size
            line_spacing = float(render_settings.line_spacing) 
            outline_width = float(render_settings.outline_width)
            outline_color = QColor(render_settings.outline_color) if outline else None
            bold = render_settings.bold
            italic = render_settings.italic
            underline = render_settings.underline
            alignment = self.main_page.button_to_alignment.get(
                1,
                self.main_page.button_to_alignment[render_settings.alignment_id],
            )
            vertical_alignment = self.main_page.button_to_vertical_alignment.get(
                1,
                VERTICAL_ALIGNMENT_CENTER,
            )
            direction = render_settings.direction
            strict_render_symbols = should_use_strict_render_symbols(trg_lng_cd)
                
            text_items_state = []
            seen_bubble_render_keys: set[tuple[tuple[int, int, int, int], str]] = set()
            for blk in blk_list:
                if is_block_ocr_empty(blk):
                    continue
                finalize_ocr_processing_contract(blk)
                if (
                    getattr(blk, "processing_action", "")
                    != PROCESSING_ACTION_TRANSLATE_INPAINT
                ):
                    blk._render_skip_reason = (
                        "processing_action_"
                        + str(
                            getattr(blk, "processing_action", "")
                            or "review"
                        )
                    )
                    continue
                x1, y1, block_width, block_height = blk.xywh

                translation_raw = blk.translation
                if should_skip_short_render_translation(blk, translation_raw):
                    continue

                render_normalization = describe_render_text_sanitization(
                    translation_raw,
                    font,
                    block_index=getattr(blk, "_debug_block_index", None),
                    image_path=image_path,
                    strict_symbols=strict_render_symbols,
                )
                translation = render_normalization.text
                blk._render_translation_raw = str(translation_raw or "")
                blk._render_text = str(translation or "")
                blk._render_normalization_applied = bool(
                    render_normalization.normalization_applied
                )
                blk._render_normalization_reasons = list(render_normalization.reasons)
                blk._render_normalization_replacements = list(
                    render_normalization.replacements
                )
                if should_skip_short_render_translation(blk, translation):
                    continue
                gate_decision = describe_text_free_render_translation_gate(
                    blk,
                    translation,
                    target_lang_code=trg_lng_cd,
                )
                if not gate_decision.render:
                    blk._text_fit_status = gate_decision.status
                    blk._render_skip_reason = gate_decision.status
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(gate_decision.reasons)
                    )
                    continue
                mask_gate_decision = describe_text_free_render_mask_gate(
                    blk,
                    target_lang_code=trg_lng_cd,
                )
                if not mask_gate_decision.render:
                    blk._text_fit_status = mask_gate_decision.status
                    blk._render_skip_reason = mask_gate_decision.status
                    blk.mask_decision = "review"
                    blk.mask_reject_reason = mask_gate_decision.status
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(mask_gate_decision.reasons)
                    )
                    continue
                duplicate_key = build_duplicate_bubble_render_key(blk)
                duplicate_gate = register_duplicate_bubble_render_key(
                    blk,
                    duplicate_key,
                    seen_bubble_render_keys,
                )
                if not duplicate_gate.render:
                    blk._text_fit_status = duplicate_gate.status
                    blk._render_skip_reason = duplicate_gate.status
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(duplicate_gate.reasons)
                    )
                    continue
                if duplicate_gate.reasons:
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(duplicate_gate.reasons)
                    )
                
                # Determine if this block should use vertical rendering
                vertical = is_vertical_block(blk, trg_lng_cd)

                text_to_wrap = translation
                source_rect, block_anchor = build_render_rects_for_block(blk)
                block_width = int(source_rect[2])
                block_height = int(source_rect[3])
                block_alignment = alignment
                block_vertical_alignment = vertical_alignment
                layout_policy = resolve_text_free_manga_layout(
                    blk,
                    source_rect,
                    target_lang_code=trg_lng_cd,
                )
                wrap_width = block_width
                if layout_policy.enabled:
                    block_alignment = layout_policy.alignment
                    block_vertical_alignment = layout_policy.vertical_alignment
                    wrap_width = min(block_width, int(layout_policy.wrap_width))
                fit_clearance = get_render_fit_clearance_for_block(
                    blk,
                    outline_width,
                    auto_max_font_profile=getattr(render_settings, "auto_max_font_profile", "current"),
                )
                translation, font_size, rendered_width, rendered_height = pyside_word_wrap(
                    text_to_wrap,
                    font, 
                    wrap_width,
                    block_height,
                    line_spacing, 
                    outline_width, 
                    bold, 
                    italic, 
                    underline,
                    block_alignment,
                    direction, 
                    max_font_size, 
                    min_font_size,
                    vertical,
                    fit_clearance=fit_clearance,
                    return_metrics=True
                )
                translation, font_size, rendered_width, rendered_height = (
                    refit_detected_bubble_text_if_underfilled(
                        blk,
                        text_to_wrap,
                        font,
                        wrap_width,
                        block_height,
                        line_spacing,
                        outline_width,
                        bold,
                        italic,
                        underline,
                        block_alignment,
                        direction,
                        max_font_size,
                        min_font_size,
                        vertical,
                        fit_clearance,
                        translation,
                        font_size,
                        rendered_width,
                        rendered_height,
                        auto_max_font_size=getattr(render_settings, "auto_max_font_size", True),
                        auto_max_font_profile=getattr(render_settings, "auto_max_font_profile", "current"),
                    )
                )
                blk._text_fit_status = (
                    "needs_review"
                    if rendered_width > wrap_width or rendered_height > block_height
                    else "fit"
                )
                if layout_policy.enabled and blk._text_fit_status != "fit":
                    blk._text_fit_status = "needs_review_text_free_layout"
                underfill_gate = describe_text_free_underfill_gate(
                    blk,
                    source_rect=source_rect,
                    rendered_width=rendered_width,
                    rendered_height=rendered_height,
                    target_lang_code=trg_lng_cd,
                )
                if blk._text_fit_status == "fit" and not underfill_gate.render:
                    blk._text_fit_status = underfill_gate.status
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(underfill_gate.reasons)
                    )
                large_mask_gate = describe_text_free_large_mask_gate(
                    blk,
                    source_rect=source_rect,
                    target_lang_code=trg_lng_cd,
                )
                if blk._text_fit_status == "fit" and not large_mask_gate.render:
                    blk._text_fit_status = large_mask_gate.status
                    blk.mask_decision = "review"
                    blk.mask_reject_reason = large_mask_gate.status
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(large_mask_gate.reasons)
                    )
                if is_embedded_ui_panel_layout_review_candidate(blk) and not is_bubble_panel_text_candidate(blk):
                    blk._text_fit_status = "needs_review_embedded_ui_panel_layout"
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union({"needs_review_embedded_ui_panel_layout"})
                    )
                review_status_gate = describe_auto_render_review_status_gate(
                    getattr(blk, "_text_fit_status", "fit")
                )
                if not review_status_gate.render:
                    blk._render_skip_reason = review_status_gate.status
                    blk._render_normalization_reasons = sorted(
                        set(getattr(blk, "_render_normalization_reasons", []) or [])
                        .union(review_status_gate.reasons)
                    )
                    continue
                blk._text_fit_metrics = {
                    "rendered_width": float(rendered_width),
                    "rendered_height": float(rendered_height),
                    "box_width": float(wrap_width),
                    "box_height": float(block_height),
                    "item_width": float(block_width),
                    "font_size": float(font_size),
                }
                
                # Language-specific formatting for state storage
                if is_no_space_lang(trg_lng_cd):
                    translation = translation.replace(' ', '')
                font_color = resolve_render_text_color(
                    blk.font_color,
                    setting_font_color,
                    render_settings.force_font_color,
                    render_settings.smart_global_apply_all,
                )
                render_markup = describe_render_text_markup(
                    translation,
                    font_family=font,
                    font_size=font_size,
                    text_color=font_color,
                    alignment=block_alignment,
                    line_spacing=line_spacing,
                    bold=bold,
                    italic=italic,
                    underline=underline,
                    direction=direction,
                    strict_symbols=strict_render_symbols,
                )
                blk._render_text = str(translation or "")
                blk._render_html = str(
                    render_markup.html_text if render_markup.html_applied else translation or ""
                )
                blk._render_html_applied = bool(render_markup.html_applied)
                blk._render_fallback_font_family = str(
                    render_markup.fallback_font_family or ""
                )
                blk._render_normalization_applied = bool(
                    render_normalization.normalization_applied
                    or render_markup.html_applied
                )
                blk._render_normalization_reasons = sorted(
                    set(render_normalization.reasons)
                    .union(render_markup.reasons)
                    .union(layout_policy.reasons)
                )
                blk._render_normalization_replacements = list(
                    render_normalization.replacements
                ) + list(render_markup.replacements)
                blk._render_centered_layout = bool(layout_policy.enabled)
                blk._render_layout_reasons = list(layout_policy.reasons)

                # Display text if on current page
                if image_path == file_on_display:
                    self.main_page.blk_rendered.emit(translation, font_size, blk, image_path)

                position, item_width, item_height = build_text_item_layout_geometry(
                    source_rect,
                    rendered_height,
                    block_vertical_alignment,
                )

                # Use TextItemProperties for consistent text item creation
                text_props = TextItemProperties(
                    text=blk._render_html,
                    font_family=font,
                    font_size=font_size,
                    text_color=font_color,
                    alignment=block_alignment,
                    line_spacing=line_spacing,
                    outline_color=outline_color,
                    outline_width=outline_width,
                    bold=bold,
                    italic=italic,
                    underline=underline,
                    position=position,
                    rotation=blk.angle,
                    scale=1.0,
                    transform_origin=blk.tr_origin_point,
                    width=item_width,
                    height=item_height,
                    direction=direction,
                    vertical=vertical,
                    vertical_alignment=block_vertical_alignment,
                    source_rect=source_rect,
                    block_anchor=block_anchor,
                    selection_outlines=[
                        OutlineInfo(0, len(translation), 
                        outline_color, 
                        outline_width, 
                        OutlineType.Full_Document)
                    ] if outline else [],
                )
                text_item_state = text_props.to_dict()
                text_item_state["translation_raw"] = str(translation_raw or "")
                text_item_state["render_text"] = str(translation or "")
                text_item_state["render_html_applied"] = bool(
                    render_markup.html_applied
                )
                text_item_state["render_fallback_font_family"] = str(
                    render_markup.fallback_font_family or ""
                )
                text_item_state["render_area_source"] = str(
                    getattr(blk, "_render_area_source", "text_bbox") or "text_bbox"
                )
                text_item_state["render_source_xyxy"] = list(
                    getattr(blk, "_render_area_xyxy", []) or []
                )
                text_item_state["render_anchor_xyxy"] = list(
                    getattr(blk, "_render_original_xyxy", []) or []
                )
                text_item_state["render_bubble_xyxy"] = list(
                    getattr(blk, "_render_bubble_xyxy", []) or []
                )
                text_item_state["render_normalization_applied"] = bool(
                    blk._render_normalization_applied
                )
                text_item_state["render_normalization_reasons"] = list(
                    blk._render_normalization_reasons
                )
                text_item_state["render_centered_layout"] = bool(layout_policy.enabled)
                text_item_state["render_layout_reasons"] = list(layout_policy.reasons)
                text_item_state["text_fit_status"] = str(
                    getattr(blk, "_text_fit_status", "fit") or "fit"
                )
                text_item_state["text_fit_metrics"] = dict(
                    getattr(blk, "_text_fit_metrics", {}) or {}
                )
                text_items_state.append(text_item_state)

            page_state = self._ensure_page_state(image_path)
            page_state['viewer_state'].update({
                'text_items_state': text_items_state
            })
            page_state['viewer_state'].update({
                'push_to_stack': True
            })
            restore_blocks = select_blocks_for_original_restore_after_render(blk_list)
            if restore_blocks and inpaint_input_img is not None and mask is not None:
                inpaint_input_img, mask, restore_stats = restore_original_for_block_masks(
                    image,
                    inpaint_input_img,
                    mask,
                    restore_blocks,
                )
                if restore_stats.get("applied"):
                    cleanup_stats = dict(cleanup_stats or {})
                    cleanup_stats["render_restore"] = restore_stats
                    patches = self.inpainting.get_inpainted_patches(mask, inpaint_input_img)
                    self.main_page.patches_processed.emit(patches, image_path)
                    self.main_page.image_ctrl.update_processing_summary(
                        image_path,
                        {
                            "render_restore_block_count": int(restore_stats.get("block_count", 0) or 0),
                            "render_restore_pixel_count": int(restore_stats.get("pixel_count", 0) or 0),
                        },
                    )
            self.main_page.image_ctrl.mark_processing_stage(
                image_path,
                "render",
                "completed",
                text_item_count=len(text_items_state),
            )
            
            self.emit_progress(index, total_images, 9, 10, False)
            if self._is_cancelled():
                self._publish_source_unit_outcomes(
                    image_path,
                    [],
                    operation_statuses=operation_statuses,
                    source_blocks=source_blocks,
                    filtered_blocks=[
                        *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                        *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                    ],
                    default_status="unjudged",
                    default_reason_code="run_cancelled_before_output_save",
                )
                self._emit_benchmark_event("batch_run_cancelled", image_path=image_path, image_index=index, total_images=total_images)
                return

            # Saving blocks with texts to history
            page_state.update({
                'blk_list': blk_list
            })
            self.main_page.image_ctrl.mark_processing_stage(
                image_path,
                "pipeline",
                "completed",
            )

            # Notify UI that this page's render state is finalized.
            # This enables a deterministic refresh when the user navigates to this page
            # during processing and misses live blk_rendered events.
            self.main_page.render_state_ready.emit(image_path)

            if image_path == file_on_display:
                self.main_page.blk_list = blk_list.copy()

            final_output_path, final_output_root = self._write_final_render_export(
                directory,
                export_token,
                image_path,
                image,
                patches,
                page_state.get("viewer_state", {}),
                export_settings,
                page_index=index,
                total_pages=total_images,
                strict_render_symbols=should_use_strict_render_symbols(trg_lng_cd),
            )
            self.main_page.register_batch_output(image_path, final_output_path)
            self._publish_source_unit_outcomes(
                image_path,
                blk_list,
                operation_statuses=operation_statuses,
                source_blocks=source_blocks,
                filtered_blocks=[
                    *((block, "ocr_rejected_empty") for block in rejected_empty_blocks),
                    *((block, "embedded_ui_filtered") for block in embedded_ui_blocks),
                ],
            )
            logger.info("Saved final translated image to %s", final_output_path)
            self.main_page.image_ctrl.update_processing_summary(
                image_path,
                {
                    "translated_image_path": final_output_path,
                    "translated_page_image_path": final_output_path,
                    "export_root": final_output_root,
                },
            )
            self._emit_benchmark_event(
                "render_end",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(blk_list or []),
                translated_image_path=final_output_path,
            )
            self._emit_benchmark_event(
                "page_done",
                image_path=image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(blk_list or []),
                patch_count=len(patches or []),
            )
            self._log_page_done(
                index,
                total_images,
                image_path,
                preview_path=final_output_path,
            )

            self.emit_progress(index, total_images, 10, 10, False)
        self._emit_benchmark_event("batch_run_done", total_images=total_images)
