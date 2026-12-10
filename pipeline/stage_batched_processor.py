from __future__ import annotations

import copy
import gc
import hashlib
import json
import logging
import math
import os
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Callable
import uuid
from urllib.parse import parse_qsl, urlsplit

import imkit as imk
import numpy as np
import psutil
from PIL import Image, UnidentifiedImageError
from PySide6.QtCore import QCoreApplication

from app.path_materialization import ensure_path_materialized
from app.projects.project_types import PROJECT_KIND_SERIES
from app.projects.stage_checkpoints import (
    apply_translation_checkpoint,
    build_detection_fingerprint,
    build_detection_identity,
    build_inpaint_fingerprint,
    build_inpaint_identity,
    build_project_ocr_fingerprint,
    build_project_ocr_identity,
    build_render_fingerprint,
    build_render_identity,
    build_skipped_stage_fingerprint,
    build_translation_fingerprint,
    build_translation_identity,
    decoded_image_sha256,
    detection_structure_signature,
    lookup_inpaint_checkpoint,
    lookup_detection_checkpoint,
    lookup_ocr_checkpoint,
    lookup_render_checkpoint,
    lookup_translation_checkpoint,
    materialize_render_checkpoint_output,
    open_stage_checkpoint_store,
    project_checkpoint_page_key,
    record_inpaint_checkpoint,
    record_detection_checkpoint,
    record_ocr_checkpoint,
    record_render_checkpoint,
    record_translation_checkpoint,
    registered_inpainter_model_identity,
    resolve_font_identity,
    restore_inpaint_block_state,
    snapshot_project_render_blocks,
    snapshot_project_translations,
)
from modules.detection.processor import TextBlockDetector
from modules.ocr.factory import OCRFactory
from modules.ocr.local_runtime import (
    LocalOCRRuntimeManager,
    NativeOCRWorkerReleaseError,
)
from modules.ocr.paddle_crop.engine import PaddleOCRVLEngine
from modules.ocr.persistent_cache import (
    OCRPersistentResultCache,
    canonical_sha256,
    snapshot_raw_ocr_result,
)
from modules.ocr.common.result_contract import (
    PROCESSING_ACTION_PRESERVE,
    PROCESSING_ACTION_REVIEW,
    PROCESSING_ACTION_TRANSLATE_INPAINT,
    assign_ocr_processing_contract,
    canonicalize_exact_duplicate_blocks,
    finalize_ocr_processing_contract,
    finalize_ocr_processing_contracts,
    select_translate_inpaint_blocks,
)
from modules.utils.project_glossary import (
    project_glossary_sha256,
)
from modules.ocr.selection import (
    STAGE_BATCHED_WORKFLOW_MODE,
    resolve_stage_batched_ocr_policy,
)
from modules.rendering.render import (
    _register_render_fallback_system_fonts,
    _render_font_has_real_glyph,
    get_best_render_area,
    resolve_render_glyph_fallback_font_family,
    resolve_render_symbol_fallback_font_family,
    should_use_strict_render_symbols,
)
from modules.translation.local_runtime import LocalGemmaRuntimeManager
from modules.translation.factory import TranslationFactory
from modules.translation.processor import Translator
from modules.utils.correction_dictionary import (
    apply_ocr_result_dictionary,
    apply_translation_result_dictionary,
)
from modules.utils.automatic_output import (
    DEFAULT_OUTPUT_ARCHIVE_IMAGE_FORMAT,
    DEFAULT_OUTPUT_IMAGE_FORMAT,
    build_archive_page_file_name,
    build_archive_staging_dir,
    build_output_file_name,
    is_single_archive_mode,
    reserve_unique_path,
    resolve_individual_output_format,
)
from modules.utils.device import resolve_device
from modules.utils.export_paths import (
    build_export_timestamp,
    export_run_root,
    resolve_export_directory,
)
from modules.utils.exceptions import OperationCancelledError
from modules.utils.image_safety import (
    ESTIMATED_PEAK_BYTES_PER_PIXEL,
    classify_memory_error,
    classify_memory_pressure,
    host_memory_snapshot,
    inspect_image_dimensions,
    wait_for_host_memory_headroom,
)
from modules.utils.stage_sweep_eta import StageSweepEtaEstimator
from modules.utils.gpu_handoff import (
    DEFAULT_MANAGED_SLEEPING_RELEASE_RATIO,
    DEFAULT_MANAGED_SLEEPING_RESIDUAL_MB,
    gpu_release_enforcement_enabled,
    DEFAULT_VRAM_RELEASE_EXPECTED_RATIO,
    wait_for_global_vram_release,
)
from modules.utils.gpu_metrics import query_cuda_handoff_metrics
from modules.utils.image_utils import (
    generate_mask,
    release_protected_mask_for_explicit_additions,
)
from modules.inpainting.runtime_contract import inpaint_outside_mask_message
from modules.utils.language_utils import get_language_code, get_layout_direction, language_codes
from modules.utils.ocr_debug import (
    OCR_EMPTY_REASON_EMBEDDED_UI_CLUSTER,
    OCR_EMPTY_REASON_NON_TEXT_RESPONSE,
    OCR_EMPTY_REASON_TEXT_FREE_NO_VISUAL_EVIDENCE,
    all_empty_blocks_are_rejected,
    drop_embedded_ui_ocr_blocks,
    drop_rejected_empty_ocr_blocks,
    split_inpaint_protected_ocr_blocks,
)
from modules.utils.ocr_quality import summarize_ocr_quality
from modules.utils.pipeline_config import (
    OCR_REQUIREMENTS,
    TRANSLATOR_REQUIREMENTS,
    get_config,
    get_inpainter_runtime,
)
from modules.utils.render_style_policy import VERTICAL_ALIGNMENT_CENTER
from modules.utils.windows_installation import assert_selected_windows_models_installed
from pipeline.inpaint_cleanup_job import (
    InpaintCleanupInput,
    run_inpaint_cleanup,
)
from modules.utils.run_report import build_run_report, write_run_report
from modules.utils.text_normalization import (
    RENDER_NORMALIZABLE_GLYPHS,
    remove_invisible_format_chars,
)
from modules.utils.textblock import (
    ensure_text_block_id,
    sort_blk_list,
    text_block_identity_map,
)
from modules.utils.translator_utils import get_raw_text, get_raw_translation

from .batch_processor import BatchProcessor
from .render_pool import QtRenderPool
from .render_worker import RenderJobInput, RenderJobResult, run_render_job
from .runtime_resource_arbiter import (
    RuntimeModelState,
    RuntimeResourceArbiter,
    shared_runtime_resource_arbiter,
)

logger = logging.getLogger(__name__)
_NATIVE_WORKER_OCR_KEYS = frozenset({"MIT 48px AR", "MIT 48px CTC"})
_SOURCE_IMAGE_FAILURE_REASONS = frozenset(
    {
        "source_identity_missing_after_detect",
        "source_reload_failed",
        "source_changed_after_detect",
    }
)


class _OCRRuntimeIdentityChangedError(RuntimeError):
    pass


class _StageHostMemoryRetryExhaustedError(RuntimeError):
    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(message)


def _clear_exception_tracebacks(error: BaseException) -> None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        current.__traceback__ = None
        current = current.__cause__ or current.__context__


def _settings_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _credential_url_identity(value: str) -> dict[str, Any] | None:
    url = str(value or "").strip()
    if not url:
        return None
    try:
        parts = urlsplit(url)
        host = str(parts.hostname or "").casefold()
        port = parts.port
    except ValueError:
        return None
    if (
        parts.scheme.casefold() not in {"http", "https"}
        or not host
        or parts.username is not None
        or parts.password is not None
    ):
        return None
    path = parts.path or "/"
    if path not in {"/v1", "/v1/chat/completions", "/layout-parsing"}:
        return None
    allowed_query_names = {"api-version", "version", "deployment"}
    safe_query = []
    for key, item in parse_qsl(parts.query, keep_blank_values=True):
        normalized_key = key.casefold().replace("_", "-")
        if normalized_key not in allowed_query_names:
            return None
        safe_query.append([key, item])
    display_host = f"[{host}]" if ":" in host else host
    authority = f"{display_host}:{port}" if port is not None else display_host
    return {
        "origin": f"{parts.scheme.casefold()}://{authority}",
        "path": path,
        "query": safe_query,
    }


def _safe_runtime_identity(identity: dict[str, Any] | None) -> dict[str, Any] | None:
    if identity is None:
        return None
    safe = copy.deepcopy(identity)
    for field_name in ("endpoint", "api_base_url"):
        value = safe.get(field_name)
        if isinstance(value, str):
            normalized = _credential_url_identity(value)
            if normalized is None:
                return None
            safe[field_name] = normalized
    return safe


def _non_secret_credential_identity(
    credentials: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, bool]]:
    allowed = {
        "api_url", "endpoint", "model", "region", "region_translator", "folder_id",
    }
    identity: dict[str, dict[str, Any]] = {}
    cacheable: dict[str, bool] = {}
    for service, fields in credentials.items():
        service_cacheable = True
        safe_fields = {
            key: value
            for key, value in fields.items()
            if key in allowed and key not in {"api_url", "endpoint"}
        }
        if any(
            key not in allowed
            and key != "save_key"
            and value not in (None, "", False)
            for key, value in fields.items()
        ):
            service_cacheable = False
        for key in ("api_url", "endpoint"):
            if key in fields:
                endpoint = _credential_url_identity(str(fields.get(key) or ""))
                if endpoint is not None:
                    safe_fields[key] = endpoint
                else:
                    service_cacheable = False
        identity[service] = safe_fields
        cacheable[service] = service_cacheable
    return identity, cacheable


class _StageRunSettingsPage:
    """실행 시점에 복사한 값만 제공하는 설정 페이지 호환 어댑터."""

    def __init__(
        self,
        values: dict[str, Any],
        translations: dict[str, str],
        value_mappings: dict[str, str],
        cacheable_stages: dict[str, bool] | None = None,
    ):
        self._values = copy.deepcopy(values)
        self._translations = copy.deepcopy(translations)
        self._value_mappings = copy.deepcopy(value_mappings)
        self._cacheable_stages = dict(cacheable_stages or {})
        self.ui = SimpleNamespace(
            tr=lambda text: self._translations.get(text, text),
            value_mappings=self._value_mappings,
        )

    def clone(self) -> _StageRunSettingsPage:
        return type(self)(
            self._values,
            self._translations,
            self._value_mappings,
            self._cacheable_stages,
        )

    def can_cache_stage(self, stage: str) -> bool:
        return bool(self._cacheable_stages.get(stage, True))

    def get_tool_selection(self, tool_type: str) -> str:
        return self._values["tools"][tool_type]

    def get_workflow_mode(self) -> str:
        return self._values["workflow_mode"]

    def is_gpu_enabled(self) -> bool:
        return bool(self._values["use_gpu"])

    def get_hd_strategy_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["hd_strategy"])

    def get_mask_refiner_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["mask_refiner"])

    def get_inpainter_runtime_settings(self, inpainter_key: str | None = None) -> dict[str, Any]:
        if inpainter_key and inpainter_key != self.get_tool_selection("inpainter"):
            raise RuntimeError("Run settings do not contain the selected inpainter configuration.")
        return copy.deepcopy(self._values["inpainter_runtime"])

    def get_paddleocr_vl_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values.get("paddleocr_vl", {}))

    def get_paddleocr_vl_spotting_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values.get("paddleocr_vl_spotting", {}))

    def get_hunyuan_ocr_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values.get("hunyuan_ocr", {}))

    def get_mangalmm_ocr_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values.get("mangalmm_ocr", {}))

    def get_gemma_local_server_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values.get("gemma_local_server", {}))

    def get_ocr_generic_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["ocr_generic"])

    def get_llm_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["llm"])

    def get_project_checkpoint_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["project_checkpoint"])

    def get_translation_memory_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["translation_memory"])

    def get_ocr_result_dictionary_rules(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._values["ocr_rules"])

    def get_translation_result_dictionary_rules(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._values["translation_rules"])

    def get_dictionary_settings(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "ocr_substitutions": self.get_ocr_result_dictionary_rules(),
            "translation_substitutions": self.get_translation_result_dictionary_rules(),
        }

    def get_export_settings(self) -> dict[str, Any]:
        return copy.deepcopy(self._values["export_settings"])

    def get_credentials(self, service: str = "") -> dict[str, Any]:
        return copy.deepcopy(self._values["credentials"].get(service, {}))


@dataclass
class StageBatchedExecutionSettings:
    settings_page: _StageRunSettingsPage
    page_languages: dict[str, tuple[str, str]]
    language_mapping: dict[str, str]
    project_glossary: list[dict[str, str]]
    export_settings: dict[str, Any]
    render_settings: Any
    report_identity: dict[str, Any]
    identity_sha256: str
    cacheable_stages: dict[str, bool] = field(default_factory=dict)
    runtime_identity_sha256: dict[str, str] = field(default_factory=dict)

    def clone(self) -> StageBatchedExecutionSettings:
        return replace(
            self,
            settings_page=self.settings_page.clone(),
            page_languages=copy.deepcopy(self.page_languages),
            language_mapping=copy.deepcopy(self.language_mapping),
            project_glossary=copy.deepcopy(self.project_glossary),
            export_settings=copy.deepcopy(self.export_settings),
            render_settings=copy.deepcopy(self.render_settings),
            report_identity=copy.deepcopy(self.report_identity),
            cacheable_stages=dict(self.cacheable_stages),
            runtime_identity_sha256=dict(self.runtime_identity_sha256),
        )

    def record_runtime_identity(self, stage: str, identity: Any) -> None:
        safe_identity = _safe_runtime_identity(identity)
        if safe_identity is None:
            return
        digest = _settings_sha256(safe_identity)
        previous = self.runtime_identity_sha256.get(stage)
        if previous is not None and previous != digest:
            raise RuntimeError(
                QCoreApplication.translate(
                    "StageBatchedProcessor",
                    "A runtime identity changed during the Stage-Batched run.",
                )
            )
        self.runtime_identity_sha256[stage] = digest

    def to_report_dict(self) -> dict[str, Any]:
        return {
            **copy.deepcopy(self.report_identity),
            "identity_sha256": self.identity_sha256,
            "runtime_identity_sha256": dict(self.runtime_identity_sha256),
        }


@dataclass
class StagePageContext:
    image_path: str
    image_name: str
    source_lang: str
    target_lang: str
    directory: str = ""
    archive_bname: str = ""
    export_token: str = ""
    export_root: str = ""
    image: Any | None = None
    source_pixel_count: int = 0
    blk_list: list[Any] = field(default_factory=list)
    precomputed_mask_details: dict[str, Any] | None = None
    detector_key: str = ""
    detector_engine: str = ""
    detector_device: str = ""
    source_decoded_sha256: str = ""
    project_checkpoint_page_key: str = ""
    detection_fingerprint: str = ""
    detection_structure_signature: str = ""
    detection_checkpoint_status: str = "disabled"
    project_ocr_fingerprint: str = ""
    project_ocr_identity: dict[str, Any] = field(default_factory=dict)
    project_ocr_hit: Any | None = None
    project_ocr_checkpoint_status: str = "disabled"
    project_translation_snapshot: list[dict[str, Any]] = field(
        default_factory=list
    )
    project_render_blocks: list[Any] = field(default_factory=list)
    project_viewer_state: dict[str, Any] = field(default_factory=dict)
    project_translation_identity: dict[str, Any] = field(default_factory=dict)
    project_translation_fingerprint: str = ""
    project_translation_checkpoint_status: str = "disabled"
    project_inpaint_identity: dict[str, Any] = field(default_factory=dict)
    project_inpaint_fingerprint: str = ""
    project_inpaint_checkpoint_status: str = "disabled"
    project_inpaint_artifact_sha256: str = ""
    project_render_identity: dict[str, Any] = field(default_factory=dict)
    project_render_fingerprint: str = ""
    project_render_checkpoint_status: str = "disabled"
    page_ocr_metrics: dict[str, int] = field(default_factory=dict)
    source_unit_outcomes: dict[str, dict[str, Any]] | None = None
    source_unit_processing_ids: dict[str, list[str]] = field(default_factory=dict)
    source_unit_mapping_reason_code: str | None = None
    ocr_canonicalization_summary: dict[str, Any] = field(
        default_factory=dict
    )
    ocr_processing_summary: dict[str, Any] = field(
        default_factory=dict
    )
    translation_blocks: list[Any] = field(default_factory=list)
    page_translation_metrics: dict[str, int | float] = field(default_factory=dict)
    paddleocr_cache_plan: Any | None = None
    paddleocr_cache_engine: Any | None = None
    raw_mask: Any | None = None
    mask: Any | None = None
    mask_details: dict[str, Any] = field(default_factory=dict)
    patches: list[dict[str, Any]] = field(default_factory=list)
    inpaint_input_img: Any | None = None
    cleanup_stats: dict[str, Any] = field(
        default_factory=lambda: {"applied": False, "component_count": 0, "block_count": 0}
    )
    inpaint_diagnostics: dict[str, Any] = field(default_factory=dict)
    no_text_detected: bool = False
    failed_stage: str = ""
    failed_reason: str = ""
    # 이 페이지가 실제로 남긴 파일. 배치 끝의 정합성 검사가 이 값을 본다.
    output_path: str = ""
    # 폴백으로 저장했다면 무엇으로 저장했는지. 빈 문자열이면 정상 렌더다.
    output_fallback_kind: str = ""
    # 페이지가 끝난 뒤 큰 배열을 놓아주기 전에 옮겨 담는 값들. 스윕이 끝난 다음
    # 집계하려고 이미지 전체를 붙들고 있을 이유는 없다.
    mask_pixel_count: int = 0
    released_buffer_bytes: int = 0

    def release_page_buffers(self) -> int:
        """이 페이지의 전체 해상도 배열을 놓아준다. 놓아준 바이트 수를 돌려준다.

        스테이지 배치 파이프라인은 실행 내내 모든 페이지의 컨텍스트를 리스트로
        들고 있다. 페이지당 원본, 인페인팅 결과, 마스크 두 장, 패치가 전부
        살아 있으면 4K 페이지 기준 60 MiB 를 넘고, 수백 페이지에서는 프로세스가
        수 GB 짜리 24 MiB 할당조차 실패하는 지경이 된다. 렌더까지 끝난 페이지의
        픽셀 데이터는 아무도 다시 보지 않으므로 그 자리에서 놓아준다.

        나중에 필요한 집계값(마스크 픽셀 수)은 놓아주기 전에 옮겨 담는다.
        """

        released = 0
        if self.mask is not None:
            try:
                self.mask_pixel_count = int(np.count_nonzero(self.mask))
            except Exception:
                self.mask_pixel_count = 0
        for name in (
            "image",
            "inpaint_input_img",
            "raw_mask",
            "mask",
            "project_ocr_hit",
            "precomputed_mask_details",
            "paddleocr_cache_plan",
        ):
            value = getattr(self, name, None)
            released += _approximate_buffer_bytes(value)
            setattr(self, name, None)
        self.paddleocr_cache_engine = None
        released += _approximate_buffer_bytes(self.patches)
        self.patches = []
        # `mask_details` 는 raw/final 마스크를 그대로 다시 참조한다. 비우지 않으면
        # 위에서 놓아준 배열이 그대로 살아남는다.
        released += _approximate_buffer_bytes(self.mask_details)
        self.mask_details = {}
        self.released_buffer_bytes += released
        return released

    def release_source_image(self) -> int:
        """원본 이미지 참조만 놓고 감지·체크포인트 정보를 보존한다."""

        released = _approximate_buffer_bytes(self.image)
        self.image = None
        self.released_buffer_bytes += released
        return released


def _approximate_buffer_bytes(value: Any) -> int:
    """중첩 컨테이너 안 numpy 배열이 차지하는 바이트 수의 근사치.

    진단 로그용이다. 정확할 필요는 없고, 순환 참조에서 멈추기만 하면 된다.
    """

    return _approximate_buffer_bytes_inner(value, set())


def _approximate_buffer_bytes_inner(value: Any, seen: set[int]) -> int:
    if value is None:
        return 0
    marker = id(value)
    if marker in seen:
        return 0
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, (str, bytes, int, float, bool)):
        return 0
    seen.add(marker)
    if isinstance(value, dict):
        return sum(
            _approximate_buffer_bytes_inner(item, seen) for item in value.values()
        )
    if isinstance(value, (list, tuple, set)):
        return sum(_approximate_buffer_bytes_inner(item, seen) for item in value)
    # 체크포인트 히트처럼 배열을 필드로 들고 있는 작은 객체.
    slots = getattr(value, "__dict__", None)
    if isinstance(slots, dict):
        return sum(
            _approximate_buffer_bytes_inner(item, seen) for item in slots.values()
        )
    return 0


@dataclass
class _PendingRenderJob:
    """전용 렌더 워커에 제출된 작업 하나를 추적한다 (파이프라인 스레드 전용 상태)."""

    future: Future
    ctx: StagePageContext
    buffer_bytes: int
    index: int
    total_images: int
    file_on_display: bool
    output_root: str
    started_monotonic: float
    render_job: RenderJobInput
    retry_count: int = 0


class _PriorRenderBookkeepingError(Exception):
    """이전 렌더 후처리 실패와 원래 예외를 유지한다."""

    def __init__(self, original: Exception) -> None:
        self.original = original
        super().__init__(str(original))


class StageBatchedProcessor(BatchProcessor):
    # 각 sweep 은 emit_progress 에 자기 이름을 직접 넘긴다. 이 표는 그 이름을 잃어버린
    # 호출이 있을 때의 안전망일 뿐이며, 로그 라벨의 근거로 쓰이지 않는다. 숫자 step 에서
    # 이름을 되찾는 방식이 오해를 만들었다. step 3 은 마스크 생성과 LaMa 통과를 모두
    # 하는 단계인데 레거시 표의 3 은 `pre-inpaint-setup` 이라, "인페인트 준비" 가 366 줄
    # 찍혔다.
    STAGE_NAMES_BY_STEP = {
        0: 'detect-all',
        2: 'ocr-all',
        3: 'inpaint-all',
        7: 'translate-all',
        9: 'render-all',
        10: 'save-and-finish',
    }

    # sweep 이 실제로 도는 순서. 숫자 step 은 레거시 호환용 식별자라서 정렬해도 실행
    # 순서가 되지 않는다. 번역(7)이 인페인팅(3)보다 먼저 돌기 때문이다.
    STAGE_SWEEP_ORDER = (
        'detect-all',
        'ocr-all',
        'translate-all',
        'inpaint-all',
        'render-all',
        'save-and-finish',
    )

    # 사용자에게 보일 단계 이름. 내부 sweep 이름을 그대로 쓰면 무슨 일이 일어나는지
    # 알 수 없다.
    STAGE_LABELS = {
        'detect-all': '텍스트 영역 검출',
        'ocr-all': '텍스트 인식(OCR)',
        'inpaint-all': '원본 텍스트 제거(인페인팅)',
        'translate-all': '번역',
        'render-all': '번역문 렌더링',
        'save-and-finish': '저장 및 마무리',
    }

    def _stage_eta_estimator(self, total: int):
        """이 실행의 (단계 x 페이지) 추정기. 페이지 수가 바뀌면 새로 만든다."""

        estimator = getattr(self, "_stage_eta", None)
        if estimator is None or estimator.page_total != max(int(total), 0):
            estimator = StageSweepEtaEstimator(
                page_total=total,
                stage_order=self.STAGE_SWEEP_ORDER,
            )
            estimator.start_run(time.monotonic())
            # 지난 실행들에서 측정한 단계 속도로 시작한다. 내장 사전 비중은 짐작이라
            # 첫 실행에서 남은 시간이 튄다. 이력이 있으면 첫 페이지부터 맞는다.
            tracker = getattr(self.main_page, "_automatic_progress_tracker", None)
            reader = getattr(tracker, "read_stage_rates", None)
            if callable(reader):
                try:
                    estimator.seed_from_history(reader())
                except Exception:
                    logger.debug("Could not seed the stage ETA model.", exc_info=True)
            # 컨테이너 기동·모델 적재처럼 페이지 수와 무관한 고정 비용도 이력에서
            # 채운다. 이게 없으면 아직 시작하지 않은 단계의 시작 비용만큼 남은
            # 시간을 계속 과소평가하고, 그 단계로 넘어가는 순간 위로 튄다.
            startup_reader = getattr(tracker, "read_stage_startups", None)
            if callable(startup_reader):
                try:
                    estimator.seed_startup_from_history(startup_reader())
                except Exception:
                    logger.debug(
                        "Could not seed the stage startup costs.",
                        exc_info=True,
                    )
            self._stage_eta = estimator
        return estimator

    def _persist_stage_rates(self) -> None:
        """이번 실행에서 측정한 단계 속도를 다음 실행을 위해 남긴다."""

        estimator = getattr(self, "_stage_eta", None)
        if estimator is None:
            return
        tracker = getattr(self.main_page, "_automatic_progress_tracker", None)
        writer = getattr(tracker, "record_stage_rates", None)
        if callable(writer):
            try:
                writer(estimator.measured_per_page_by_stage())
            except Exception:
                logger.debug("Could not persist the stage ETA model.", exc_info=True)
        startup_writer = getattr(tracker, "record_stage_startups", None)
        if callable(startup_writer):
            try:
                startup_writer(estimator.measured_startup_by_stage())
            except Exception:
                logger.debug(
                    "Could not persist the stage startup costs.",
                    exc_info=True,
                )

    def observe_progress(
        self,
        stage_name: str,
        index: int,
        total: int,
        step: int,
        steps: int,
    ) -> dict[str, float | None]:
        """단계 sweep 모델로 진행률과 남은 시간을 계산한다.

        레거시 외삽은 첫 sweep 의 마지막 페이지를 실행 종료로 착각해
        `overall=99.8% eta=00:00:02` 를 냈다. 여기서는 남은 sweep 이 모두 계산에
        들어간다.
        """

        estimator = self._stage_eta_estimator(total)
        estimator.observe(stage_name, index, time.monotonic())
        return {
            "progress_fraction": estimator.progress_fraction(),
            "eta_seconds": estimator.remaining_seconds(),
            # 파이프라인 전 단계의 남은 시간과 상태. UI 가 마우스를 올렸을 때
            # 보여준다.
            "eta_by_stage": [
                {**row, "label": self.STAGE_LABELS.get(row["stage"], row["stage"])}
                for row in estimator.remaining_by_stage()
            ],
        }

    def describe_progress(self, stage_name: str, index: int, total: int) -> str:
        label = self.STAGE_LABELS.get(stage_name, stage_name)
        return f"{label}: {index + 1}/{total} 페이지"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._timestamp: str = ""
        self._prewarm_executor: ThreadPoolExecutor | None = None
        self._prewarm_jobs: dict[str, Future] = {}
        # 페이지 캐시 프리페치는 GPU 를 쓰지 않고 디스크만 읽는다. 런타임 명령 실행기
        # (max_workers=1)를 8초 동안 붙들면 다음 런타임 명령이 그만큼 밀리므로,
        # 별도 실행기에 둔다.
        self._page_cache_executor: ThreadPoolExecutor | None = None
        self._gemma_prefetch_job: Future | None = None
        self._ocr_container_prewarm_job: Future | None = None
        self._prewarm_cancel_event = threading.Event()
        self._runtime_resource_arbiter_instance = shared_runtime_resource_arbiter(
            self.main_page
        )
        self._inpainter_runtime_lease_held = False
        self._runtime_gpu_start_baselines: dict[str, dict[str, Any]] = {}
        self._runtime_gpu_release_required: set[str] = set()
        self._runtime_progress_lock = threading.RLock()
        self._runtime_progress_started: dict[tuple[str, str], float] = {}
        self._paddleocr_cache_store: OCRPersistentResultCache | None = None
        self._paddleocr_cache_identity: dict[str, Any] | None = None
        self._ocr_dispatch_identity: dict[str, Any] | None = None
        self._project_checkpoint_store = None
        self._project_checkpoint_page_keys: list[str] = []
        # Phase 3a: 인페인팅 sweep 뒤에 렌더(약 300ms/page)를 숨기는 전용 단일
        # 워커. 렌더 워커는 순수 함수이므로 별도 실행기에 둔다 — 공유
        # QThreadPool/prewarm 실행기와 절대 섞지 않는다.
        self._render_executor: QtRenderPool | None = None
        self._render_cancel_event = threading.Event()
        self._pending_render_jobs: list[_PendingRenderJob] = []
        self._pending_render_memory_retries: list[
            tuple[_PendingRenderJob, BaseException]
        ] = []
        self._released_page_buffer_bytes = 0
        self._render_context_cache: tuple[Any, str] | None = None
        self._run_settings_snapshot: StageBatchedExecutionSettings | None = None
        self._stage_run_lock = threading.Lock()
        self._stage_run_lock_token: object | None = None
        self._stage_factory_cache_scope: str | None = None
        self._stage_gemma_runtime_ensure_originals: list[tuple[Any, Any]] = []
        self._stage_gemma_runtime_ensure_metrics: dict[str, int] = {}

    def capture_execution_settings(
        self,
        image_paths: list[str],
    ) -> StageBatchedExecutionSettings:
        main = self.main_page
        settings = main.settings_page
        paths = list(image_paths)
        page_languages: dict[str, tuple[str, str]] = {}
        for path in paths:
            state = main.image_ctrl.ensure_page_state(path)
            page_languages[path] = (
                str(state.get("source_lang", main.s_combo.currentText())),
                str(state.get("target_lang", main.t_combo.currentText())),
            )
        language_mapping = copy.deepcopy(dict(main.lang_mapping))
        tools = {
            name: settings.get_tool_selection(name)
            for name in ("ocr", "translator", "detector", "inpainter")
        }
        project_tools_active = bool(
            getattr(main, "project_file", None)
            or getattr(main, "image_files", None)
        )
        if getattr(main, "project_kind", None) == PROJECT_KIND_SERIES:
            series_controller = getattr(main, "series_ctrl", None)
            is_child_active = getattr(
                series_controller,
                "is_child_project_active",
                None,
            )
            project_tools_active = bool(
                callable(is_child_active) and is_child_active()
            )
        get_project_tools = getattr(settings, "get_project_tool_selections", None)
        project_tools = get_project_tools() if project_tools_active and callable(
            get_project_tools
        ) else None
        if project_tools is not None:
            if not isinstance(project_tools, dict) or not set(project_tools) <= {
                "ocr",
                "translator",
            }:
                raise ValueError("Invalid project tool selections.")
            if any(
                type(value) is not str or not value
                for value in project_tools.values()
            ):
                raise ValueError("Invalid project tool selections.")
            tools.update(project_tools)
        workflow_mode = settings.get_workflow_mode()
        first_source = next(iter(page_languages.values()))[0] if page_languages else main.s_combo.currentText()
        first_source_english = language_mapping.get(first_source, first_source)
        policy = resolve_stage_batched_ocr_policy(
            STAGE_BATCHED_WORKFLOW_MODE,
            tools["ocr"],
            first_source_english,
            tools["translator"],
        )
        ocr_engine = str(policy.primary_ocr_engine or "")

        values: dict[str, Any] = {
            "tools": tools,
            "workflow_mode": workflow_mode,
            "use_gpu": bool(settings.is_gpu_enabled()),
            "hd_strategy": copy.deepcopy(settings.get_hd_strategy_settings()),
            "mask_refiner": copy.deepcopy(settings.get_mask_refiner_settings()),
            "inpainter_runtime": copy.deepcopy(
                settings.get_inpainter_runtime_settings(tools["inpainter"])
            ),
            "ocr_generic": copy.deepcopy(settings.get_ocr_generic_settings()),
            "llm": copy.deepcopy(settings.get_llm_settings()),
            "translation_memory": copy.deepcopy(
                settings.get_translation_memory_settings()
            ),
            "project_checkpoint": copy.deepcopy(
                settings.get_project_checkpoint_settings()
            ),
            "ocr_rules": copy.deepcopy(settings.get_ocr_result_dictionary_rules()),
            "translation_rules": copy.deepcopy(
                settings.get_translation_result_dictionary_rules()
            ),
            "export_settings": copy.deepcopy(settings.get_export_settings()),
        }
        if ocr_engine == "PaddleOCR VL":
            values["paddleocr_vl"] = copy.deepcopy(
                settings.get_paddleocr_vl_settings(migrate=False)
            )
        elif ocr_engine == "PaddleOCR VL Spotting":
            values["paddleocr_vl_spotting"] = copy.deepcopy(
                settings.get_paddleocr_vl_spotting_settings()
            )
        elif ocr_engine == "HunyuanOCR":
            values["hunyuan_ocr"] = copy.deepcopy(settings.get_hunyuan_ocr_settings())
        elif ocr_engine == "MangaLMM":
            values["mangalmm_ocr"] = copy.deepcopy(settings.get_mangalmm_ocr_settings())
        translator_key = str(tools["translator"] or "")
        mapped_translator_key = settings.ui.value_mappings.get(
            translator_key,
            translator_key,
        )
        normalize_service = getattr(settings, "_normalize_service_name", None)
        normalized_translator_service = (
            str(normalize_service(mapped_translator_key))
            if callable(normalize_service)
            else str(mapped_translator_key)
        )
        if normalized_translator_service in {
            "Custom Local Server(Gemma)",
            "Custom Local Server",
        }:
            values["gemma_local_server"] = copy.deepcopy(
                settings.get_gemma_local_server_settings(migrate=False)
            )

        translations = {
            label: settings.ui.tr(label)
            for label in (
                "Resize", "Crop", "Original", "Microsoft Azure", "Google Cloud",
                "Open AI GPT", "Anthropic Claude", "Google Gemini", "Deepseek",
                "DeepL", "Yandex", "Custom Service", "Custom Local Server(Gemma)",
                "Custom Local Server", "Deepseek-v3", "GPT-4.1", "GPT-4.1-mini",
                "Claude-4.6-Sonnet", "Claude-4.5-Haiku", "Gemini-3.0-Flash",
                "Gemini-2.5-Pro", "Microsoft Translator",
            )
        }
        translation_credential_services = {
            translator_key,
            str(TRANSLATOR_REQUIREMENTS.get(translator_key, ("", ()))[0] or ""),
        }
        ocr_credential_services = {
            ocr_engine,
            str(OCR_REQUIREMENTS.get(ocr_engine, ("", ()))[0] or ""),
        }
        credential_services = translation_credential_services | ocr_credential_services
        credentials: dict[str, dict[str, Any]] = {}
        for service in filter(None, credential_services):
            credential = copy.deepcopy(settings.get_credentials(service))
            credentials[service] = credential
            normalize_service = getattr(settings, "_normalize_service_name", None)
            normalized_service = (
                str(normalize_service(service)) if callable(normalize_service) else service
            )
            credentials[normalized_service] = credential
            translated_service = translations.get(normalized_service)
            if translated_service:
                credentials[translated_service] = credential
        values["credentials"] = credentials

        project_glossary = copy.deepcopy(
            getattr(main, "project_glossary", None)
            if getattr(main, "project_glossary", None) is not None
            else settings.get_project_glossary_settings()
        )
        resolved_export = getattr(main, "get_resolved_export_settings", None)
        export_settings = copy.deepcopy(
            resolved_export() if callable(resolved_export) else values["export_settings"]
        )
        render_settings = copy.deepcopy(main.render_settings())

        credential_identity, credential_cacheable = _non_secret_credential_identity(
            credentials
        )

        def stage_credential_identity(
            services: set[str],
        ) -> tuple[dict[str, Any], bool]:
            names: set[str] = set()
            normalize_service = getattr(settings, "_normalize_service_name", None)
            for service in services:
                normalized = (
                    str(normalize_service(service))
                    if callable(normalize_service)
                    else service
                )
                names.update((service, normalized))
                translated = translations.get(normalized)
                if translated:
                    names.add(translated)
            selected = {
                name: credential_identity[name]
                for name in sorted(names)
                if name in credential_identity
            }
            return selected, all(
                credential_cacheable.get(name, True)
                for name in names
                if name in credential_identity
            )

        glossary_digest = project_glossary_sha256(project_glossary)
        ocr_settings_key = {
            "PaddleOCR VL": "paddleocr_vl",
            "PaddleOCR VL Spotting": "paddleocr_vl_spotting",
            "HunyuanOCR": "hunyuan_ocr",
            "MangaLMM": "mangalmm_ocr",
        }.get(ocr_engine, "")
        ocr_settings_identity = copy.deepcopy(values.get(ocr_settings_key, {}))
        ocr_settings_cacheable = True
        for field_name in ("server_url", "api_url", "endpoint"):
            if field_name in ocr_settings_identity:
                endpoint = _credential_url_identity(
                    str(ocr_settings_identity[field_name] or "")
                )
                if endpoint is None:
                    ocr_settings_cacheable = False
                    ocr_settings_identity.pop(field_name)
                else:
                    ocr_settings_identity[field_name] = endpoint
        ocr_credentials, ocr_credentials_cacheable = stage_credential_identity(
            ocr_credential_services
        )
        translate_credentials, translate_credentials_cacheable = (
            stage_credential_identity(translation_credential_services)
        )
        cacheable_stages = {
            "ocr": ocr_settings_cacheable and ocr_credentials_cacheable,
            "translate": translate_credentials_cacheable,
        }
        settings_view = _StageRunSettingsPage(
            values,
            translations,
            copy.deepcopy(settings.ui.value_mappings),
            cacheable_stages,
        )
        stage_configs = {
            "detect": {"detector": tools["detector"], "use_gpu": values["use_gpu"]},
            "ocr": {
                "mode": tools["ocr"], "engine": ocr_engine,
                "settings": ocr_settings_identity,
                "generic": values["ocr_generic"],
                "rules": values["ocr_rules"],
                "credentials": ocr_credentials,
                "cache_identity_available": cacheable_stages["ocr"],
            },
            "translate": {
                "translator": translator_key, "ocr": tools["ocr"],
                "llm": values["llm"],
                "gemma": values.get("gemma_local_server", {}),
                "memory": values["translation_memory"],
                "rules": values["translation_rules"],
                "glossary_sha256": glossary_digest,
                "credentials": translate_credentials,
                "cache_identity_available": cacheable_stages["translate"],
            },
            "inpaint": {
                "inpainter": tools["inpainter"], "runtime": values["inpainter_runtime"],
                "hd_strategy": values["hd_strategy"], "mask_refiner": values["mask_refiner"],
            },
            "render": {
                "settings": settings.get_text_rendering_settings(),
                "render": render_settings,
            },
            "output": export_settings,
        }
        report_identity = {
            "schema_version": 1,
            "workflow_mode": STAGE_BATCHED_WORKFLOW_MODE,
            "stage_configuration_sha256": {
                stage: _settings_sha256(config) for stage, config in stage_configs.items()
            },
            "page_languages_sha256": _settings_sha256(page_languages),
        }
        return StageBatchedExecutionSettings(
            settings_page=settings_view,
            page_languages=page_languages,
            language_mapping=language_mapping,
            project_glossary=project_glossary,
            export_settings=export_settings,
            render_settings=render_settings,
            report_identity=report_identity,
            identity_sha256=_settings_sha256(report_identity),
            cacheable_stages=cacheable_stages,
        )

    def reserve_execution_settings(
        self,
        image_paths: list[str],
    ) -> tuple[StageBatchedExecutionSettings, object]:
        run_lock = getattr(self, "_stage_run_lock", None)
        if run_lock is None:
            run_lock = threading.Lock()
            self._stage_run_lock = run_lock
        if not run_lock.acquire(blocking=False):
            raise RuntimeError(
                QCoreApplication.translate(
                    "StageBatchedProcessor",
                    "A Stage-Batched run is already active.",
                )
            )
        token = object()
        self._stage_run_lock_token = token
        try:
            if not self.can_capture_execution_settings():
                raise RuntimeError(
                    QCoreApplication.translate(
                        "StageBatchedProcessor",
                        "The Stage-Batched run could not start with the captured settings.",
                    )
                )
            return self.capture_execution_settings(list(image_paths)), token
        except Exception:
            self.release_execution_reservation(token)
            raise

    def release_execution_reservation(self, token: object) -> None:
        if getattr(self, "_stage_run_lock_token", None) is not token:
            return
        self._stage_run_lock_token = None
        self._stage_run_lock.release()

    def can_capture_execution_settings(self) -> bool:
        settings = getattr(self.main_page, "settings_page", None)
        return bool(
            settings is not None
            and all(
                callable(getattr(settings, name, None))
                for name in (
                    "get_tool_selection", "get_workflow_mode", "is_gpu_enabled",
                    "get_hd_strategy_settings", "get_mask_refiner_settings",
                    "get_inpainter_runtime_settings", "get_ocr_generic_settings",
                    "get_llm_settings", "get_translation_memory_settings",
                    "get_project_checkpoint_settings", "get_ocr_result_dictionary_rules",
                    "get_translation_result_dictionary_rules", "get_export_settings",
                    "get_credentials", "get_text_rendering_settings",
                )
            )
            and getattr(settings, "ui", None) is not None
            and callable(getattr(self.main_page, "render_settings", None))
            and callable(
                getattr(getattr(self.main_page, "image_ctrl", None), "ensure_page_state", None)
            )
        )

    def _settings_page(self):
        snapshot = getattr(self, "_run_settings_snapshot", None)
        return (
            snapshot.settings_page
            if snapshot is not None
            else getattr(self.main_page, "settings_page", None)
        )

    def _factory_cache_options(self) -> dict[str, str]:
        scope = getattr(self, "_stage_factory_cache_scope", None)
        return (
            {"cache_scope": scope}
            if scope and getattr(self, "_run_settings_snapshot", None) is not None
            else {}
        )

    def _ocr_cache_identity_available(self) -> bool:
        snapshot = getattr(self, "_run_settings_snapshot", None)
        return snapshot is None or bool(snapshot.cacheable_stages.get("ocr", True))

    def _with_run_settings_identity(
        self,
        identity: dict[str, Any] | None,
        stage: str,
    ):
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if identity is not None and snapshot is not None:
            stage_hashes = snapshot.report_identity["stage_configuration_sha256"]
            identity["execution_settings_sha256"] = stage_hashes[stage]
        return identity

    @staticmethod
    def _stable_ocr_cache_identity(identity: dict[str, Any] | None):
        stable = _safe_runtime_identity(identity)
        if stable is None:
            return None
        if bool(stable.get("router")):
            stable.pop("router_model_generation", None)
            stable.pop("router_loaded_model", None)
        return stable

    def _record_actual_ocr_dispatch_identity(
        self,
        identity: dict[str, Any] | None,
    ) -> None:
        if identity is None:
            return
        current = getattr(self, "_ocr_dispatch_identity", None)
        if current is not None and current != identity:
            raise _OCRRuntimeIdentityChangedError(
                "ocr_runtime_identity_changed_after_page"
            )
        self._ocr_dispatch_identity = copy.deepcopy(identity)
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if snapshot is not None:
            snapshot.record_runtime_identity("ocr", identity)

    @contextmanager
    def _ocr_router_inference_lease(
        self,
        runtime_manager: LocalOCRRuntimeManager,
        engine_key: str,
        settings_page: Any,
        *,
        device: str,
        expected_cache_identity: str | None = None,
        expected_runtime_identity: dict[str, Any] | None = None,
    ):
        pair = runtime_manager.router_pair_for_engine(
            engine_key,
            settings_page,
        )
        with runtime_manager.router_inference_lease(
            engine_key,
            settings_page,
            resource_arbiter=self._runtime_resource_arbiter(),
            device=device,
        ) as model_alias:
            identity = runtime_manager.get_ocr_cache_identity(
                engine_key,
                settings_page,
                require_loaded=True,
            )
            if identity is None and pair is not None:
                raise _OCRRuntimeIdentityChangedError(
                    "ocr_runtime_identity_unavailable_at_dispatch"
                )
            if identity is not None:
                stable_identity = self._stable_ocr_cache_identity(identity)
                if (
                    expected_runtime_identity is not None
                    and stable_identity
                    != self._stable_ocr_cache_identity(expected_runtime_identity)
                ):
                    raise _OCRRuntimeIdentityChangedError(
                        "ocr_runtime_identity_changed_before_dispatch"
                    )
                actual_cache_identity = self._ocr_cache_identity_from_runtime(
                    engine_key,
                    identity,
                )
                if (
                    expected_cache_identity is not None
                    and actual_cache_identity != expected_cache_identity
                ):
                    raise _OCRRuntimeIdentityChangedError(
                        "ocr_runtime_identity_changed_before_dispatch"
                    )
                self._record_actual_ocr_dispatch_identity(identity)
            yield model_alias

    def _ocr_cache_identity_from_runtime(
        self,
        engine_key: str,
        runtime_identity: dict[str, Any] | None,
    ) -> str | None:
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if snapshot is None:
            return None
        if not snapshot.cacheable_stages.get("ocr", True):
            return None
        config_identity = snapshot.report_identity["stage_configuration_sha256"]["ocr"]
        if engine_key in {"HunyuanOCR", "MangaLMM"}:
            if runtime_identity is None:
                return None
            stable_runtime_identity = self._stable_ocr_cache_identity(runtime_identity)
            if stable_runtime_identity is None:
                return None
            return _settings_sha256(
                {
                    "settings_sha256": config_identity,
                    "runtime": stable_runtime_identity,
                }
            )
        if engine_key in _NATIVE_WORKER_OCR_KEYS:
            return config_identity
        return None

    def _ocr_result_cache_identity(
        self,
        engine_key: str,
        settings_page: Any,
    ) -> str | None:
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if snapshot is None:
            return None
        if not snapshot.cacheable_stages.get("ocr", True):
            return None
        config_identity = snapshot.report_identity["stage_configuration_sha256"]["ocr"]
        if engine_key in {"HunyuanOCR", "MangaLMM"}:
            manager = getattr(self.main_page, "local_ocr_runtime_manager", None)
            if not isinstance(manager, LocalOCRRuntimeManager):
                return None
            runtime_identity = manager.get_ocr_cache_identity(
                engine_key,
                settings_page,
                require_loaded=True,
            )
            if runtime_identity is None:
                return None
            return self._ocr_cache_identity_from_runtime(
                engine_key,
                runtime_identity,
            )
        if engine_key in _NATIVE_WORKER_OCR_KEYS:
            return config_identity
        return None

    def _effective_export_settings(self, settings_page) -> dict:
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if snapshot is not None:
            return copy.deepcopy(snapshot.export_settings)
        return super()._effective_export_settings(settings_page)

    def _stage_tr(self, text: str) -> str:
        return QCoreApplication.translate("StageBatchedProcessor", text)

    def _prewarm_progress(self, **payload: Any) -> None:
        payload.setdefault("phase", "runtime_prewarm")
        payload.setdefault("service", "batch")
        payload.setdefault("status", "running")
        payload["runtime_prewarm"] = True
        self._report_runtime_progress(**payload)

    def _raise_if_cancelled(self) -> None:
        checker = getattr(self.main_page, "is_current_task_cancelled", None)
        try:
            cancelled = bool(checker()) if callable(checker) else bool(self._is_cancelled())
        except Exception:
            cancelled = bool(self._is_cancelled())
        if cancelled:
            # 렌더 워커(별도 스레드)가 취소를 즉시 보도록 함께 신호한다 —
            # 그러지 않으면 teardown 때까지 진행 중인 렌더 작업이 계속 돈다.
            render_cancel_event = getattr(self, "_render_cancel_event", None)
            if render_cancel_event is not None:
                render_cancel_event.set()
            raise OperationCancelledError("Automatic translation was cancelled.")

    def _ensure_prewarm_executor(self) -> ThreadPoolExecutor:
        if self._prewarm_executor is None:
            self._prewarm_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ct-runtime-command",
            )
        return self._prewarm_executor

    def _runtime_resource_arbiter(self) -> RuntimeResourceArbiter:
        arbiter = shared_runtime_resource_arbiter(self.main_page)
        self._runtime_resource_arbiter_instance = arbiter
        return arbiter

    def _runtime_gpu_baselines(self) -> dict[str, dict[str, Any]]:
        baselines = getattr(self, "_runtime_gpu_start_baselines", None)
        if not isinstance(baselines, dict):
            baselines = {}
            self._runtime_gpu_start_baselines = baselines
        return baselines

    def _runtime_gpu_release_services(self) -> set[str]:
        required = getattr(self, "_runtime_gpu_release_required", None)
        if not isinstance(required, set):
            required = set()
            self._runtime_gpu_release_required = required
        return required

    def _capture_runtime_gpu_start_baseline(self, service: str) -> None:
        """Remember driver-total memory before a managed GPU model loads."""

        self._runtime_gpu_baselines()[service] = query_cuda_handoff_metrics()

    def _verify_managed_runtime_gpu_release(
        self,
        service: str,
        release_report: Any,
        *,
        before: dict[str, Any],
    ) -> dict[str, Any]:
        """관리형 Docker 모델의 GPU 반환을 측정해 게이트 결과로 돌려준다.

        측정과 기록은 항상 수행한다. 결과를 실패로 처리할지는
        `gpu_handoff.gpu_release_enforcement_enabled()`가 정하며 기본값은
        처리하지 않는 것이다. 드라이버 보고 노이즈 하나로 폴더 전체 작업이
        중단되는 편이 미확인 잔여 메모리보다 나쁘다.
        """

        report = release_report if isinstance(release_report, dict) else {}
        release_required = self._runtime_gpu_release_services()
        if bool(report.get("gpu_release_expected", False)):
            release_required.add(service)
        sleeping_runtime = str(report.get("runtime_state") or "") == "sleeping"
        gate = wait_for_global_vram_release(
            before,
            gpu_release_expected=service in release_required,
            driver_baseline=self._runtime_gpu_baselines().get(service),
            expected_drop_ratio=(
                DEFAULT_MANAGED_SLEEPING_RELEASE_RATIO
                if sleeping_runtime
                else DEFAULT_VRAM_RELEASE_EXPECTED_RATIO
            ),
            residual_allowance_mb=(
                DEFAULT_MANAGED_SLEEPING_RESIDUAL_MB
                if sleeping_runtime
                else 0.0
            ),
        )
        self._record_runtime_performance(
            service=service,
            operation="vram_release_gate",
            elapsed_ms=float(gate.get("elapsed_sec", 0.0) or 0.0) * 1000.0,
            outcome=str(gate.get("status") or "unknown"),
        )
        if bool(gate.get("observed", False)):
            release_required.discard(service)
            self._runtime_gpu_baselines().pop(service, None)
        return gate

    def _managed_runtime_stale_cleanup(
        self,
        service: str,
        runtime_manager: Any,
    ) -> None:
        """Stop a cancelled model load without bypassing its VRAM gate."""

        before = query_cuda_handoff_metrics()
        if self._router_runtime_is_active(runtime_manager):
            release_report = runtime_manager.shutdown(
                resource_arbiter=self._runtime_resource_arbiter(),
                runtime_service=service,
                # 이미 취소된 적재를 되돌리는 정리다. 취소 검사기를 넘기면 정리
                # 자체가 즉시 취소되어 컨테이너가 남는다.
                cancel_checker=self._cleanup_cancel_checker,
            )
        else:
            release_report = runtime_manager.shutdown()
        gate = self._verify_managed_runtime_gpu_release(
            service,
            release_report,
            before=before,
        )
        self._handle_unconfirmed_gpu_release(service, gate)

    def _handle_unconfirmed_gpu_release(
        self,
        service: str,
        gate: dict[str, Any],
    ) -> None:
        """GPU 반환이 확인되지 않았을 때의 단일 처리 지점.

        기본값은 경고만 남기고 계속 진행하는 것이다. 회귀 조사에서 다시 강제하려면
        `COMIC_TRANSLATE_ENFORCE_GPU_RELEASE=1`을 설정한다.
        """

        if not bool(gate.get("required")) or bool(gate.get("observed")):
            return
        if gpu_release_enforcement_enabled():
            raise RuntimeError(
                QCoreApplication.translate(
                    "StageBatchedProcessor",
                    "Managed runtime GPU release was not confirmed.",
                )
            )
        logger.warning(
            "%s 런타임의 GPU 반환을 확인하지 못했습니다(status=%s). 실행은 계속합니다.",
            service,
            gate.get("status", "unknown"),
        )

    @staticmethod
    def _router_runtime_is_active(runtime_manager: Any) -> bool:
        if not isinstance(
            runtime_manager,
            (LocalOCRRuntimeManager, LocalGemmaRuntimeManager),
        ):
            return False
        checker = getattr(runtime_manager, "router_is_active", None)
        if not callable(checker):
            return False
        try:
            return bool(checker())
        except Exception:
            return False

    def _prewarm_cancel_checker(self) -> bool:
        cancel_event = getattr(self, "_prewarm_cancel_event", None)
        if cancel_event is not None and cancel_event.is_set():
            return True
        checker = getattr(self.main_page, "is_current_task_cancelled", None)
        try:
            return bool(checker()) if callable(checker) else bool(self._is_cancelled())
        except Exception:
            return bool(self._is_cancelled())

    @staticmethod
    def _cleanup_cancel_checker() -> bool:
        """런타임 정리는 절대 취소되지 않는다.

        정리는 실행이 끝났거나 취소된 뒤에 돈다. 그 시점에는 일반 취소 검사기가
        이미 True이고(`_shutdown_prewarm_executor`가 취소 이벤트를 설정한 직후에
        정리가 시작된다), 그것을 그대로 넘기면 컨테이너 정지가 자기 자신을 취소해
        `Router terminal cleanup failed: Router operation cancelled` 로 끝난다.
        그러면 컨테이너와 GPU가 그대로 남는다. 정리에는 취소가 없어야 한다.
        """

        return False

    def _reset_prewarm_lifecycle(self) -> None:
        cancel_event = getattr(self, "_prewarm_cancel_event", None)
        if cancel_event is None:
            self._prewarm_cancel_event = threading.Event()
        else:
            cancel_event.clear()
        arbiter = getattr(self, "_runtime_resource_arbiter_instance", None)
        if arbiter is None and getattr(self, "main_page", None) is not None:
            arbiter = self._runtime_resource_arbiter()
        if arbiter is not None:
            arbiter.reset()
        self._inpainter_runtime_lease_held = False
        self._runtime_gpu_baselines().clear()
        self._runtime_gpu_release_services().clear()
        with self._runtime_progress_lock:
            self._runtime_progress_started.clear()

    def _runtime_progress_callback(self) -> Callable[[dict[str, Any]], None]:
        def observe(event: dict[str, Any]) -> None:
            payload = dict(event or {})
            service = str(payload.get("service") or "runtime").strip().lower()
            step_key = str(payload.get("step_key") or "runtime").strip().lower()
            status = str(payload.get("status") or "running").strip().lower()
            key = (service, step_key)
            now = time.perf_counter()
            runtime_lock = getattr(self, "_runtime_progress_lock", None)
            if runtime_lock is None:
                runtime_lock = threading.RLock()
                self._runtime_progress_lock = runtime_lock
            if not hasattr(self, "_runtime_progress_started"):
                self._runtime_progress_started = {}
            with runtime_lock:
                if status in {"starting", "running", "waiting", "waiting_health"}:
                    progress_started_now = key not in self._runtime_progress_started
                    self._runtime_progress_started.setdefault(key, now)
                elif status in {"completed", "ready", "failed", "cancelled"}:
                    progress_started_now = False
                    started = self._runtime_progress_started.pop(key, None)
                else:
                    progress_started_now = False
                    started = None
            if status in {"starting", "running", "waiting", "waiting_health"}:
                if progress_started_now and step_key in {
                    "container_start",
                    "container_recreate",
                    "compose_up",
                    "compose_recreate",
                }:
                    self._record_runtime_transition(
                        service=service,
                        to_state="process_starting",
                    )
                elif progress_started_now and step_key in {
                    "health_wait",
                    "model_validation",
                    "prewarm",
                }:
                    self._record_runtime_transition(
                        service=service,
                        to_state="model_loading",
                    )
            elif status in {"completed", "ready", "failed", "cancelled"}:
                elapsed_ms = (
                    max(0.0, now - started) * 1000.0
                    if started is not None
                    else 0.0
                )
                outcome = (
                    "completed"
                    if status in {"completed", "ready"}
                    else status
                )
                self._record_runtime_performance(
                    service=service,
                    operation=step_key,
                    elapsed_ms=elapsed_ms,
                    outcome=outcome,
                )
                if status in {"completed", "ready"}:
                    if step_key in {
                        "container_start",
                        "container_recreate",
                        "compose_up",
                        "compose_recreate",
                    }:
                        to_state = "process_ready"
                    elif step_key in {
                        "health_wait",
                        "health_probe",
                        "model_validation",
                        "prewarm",
                    }:
                        to_state = "model_ready"
                    else:
                        to_state = "process_ready"
                else:
                    to_state = "stopped"
                self._record_runtime_transition(
                    service=service,
                    to_state=to_state,
                    elapsed_ms=elapsed_ms,
                    outcome=outcome,
                )

            callback = getattr(
                self.main_page,
                "report_runtime_progress",
                None,
            )
            if callable(callback):
                callback(payload)

        return observe

    def _start_prewarm(
        self,
        key: str,
        label: str,
        service: str,
        fn: Callable[[], None],
        *,
        stale_cleanup: Callable[[], None] | None = None,
    ) -> None:
        if key in self._prewarm_jobs:
            return
        self._raise_if_cancelled()
        self._prewarm_progress(
            service=service,
            status="starting",
            step_key=f"{key}_prewarm",
            message=self._stage_tr("{label} Docker 예열을 시작합니다.").format(label=label),
        )

        arbiter = self._runtime_resource_arbiter()
        token = arbiter.token(service)

        def runner() -> None:
            if self._prewarm_cancel_checker():
                raise OperationCancelledError(f"{label} prewarm was cancelled before startup.")
            started_at = time.perf_counter()
            outcome = "completed"
            try:
                with arbiter.model_start(
                    token,
                    cancel_checker=self._prewarm_cancel_checker,
                    stale_cleanup=stale_cleanup,
                ):
                    self._capture_runtime_gpu_start_baseline(service)
                    fn()
                if self._prewarm_cancel_checker():
                    with arbiter.model_release(service):
                        if callable(stale_cleanup):
                            stale_cleanup()
                    raise OperationCancelledError(
                        f"{label} prewarm was cancelled after startup."
                    )
            except OperationCancelledError:
                outcome = "cancelled"
                raise
            except Exception:
                outcome = "failed"
                raise
            finally:
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                self._record_runtime_performance(
                    service=service,
                    operation="start",
                    elapsed_ms=elapsed_ms,
                    outcome=outcome,
                )
            self._prewarm_progress(
                service=service,
                status="ready",
                step_key=f"{key}_prewarm_ready",
                message=self._stage_tr("{label} Docker 예열이 완료되었습니다.").format(label=label),
            )

        self._prewarm_jobs[key] = self._ensure_prewarm_executor().submit(runner)

    def _run_runtime_fallback(
        self,
        *,
        service: str,
        fallback: Callable[[], None],
        stale_cleanup: Callable[[], None] | None = None,
    ) -> None:
        started_at = time.perf_counter()
        outcome = "completed"
        arbiter = self._runtime_resource_arbiter()
        token = arbiter.token(service)
        try:
            with arbiter.model_start(
                token,
                cancel_checker=self._prewarm_cancel_checker,
                stale_cleanup=stale_cleanup,
            ):
                self._capture_runtime_gpu_start_baseline(service)
                fallback()
            if self._prewarm_cancel_checker():
                with arbiter.model_release(service):
                    if callable(stale_cleanup):
                        stale_cleanup()
                raise OperationCancelledError(
                    f"{service} startup was cancelled after model load."
                )
        except OperationCancelledError:
            outcome = "cancelled"
            raise
        except Exception:
            outcome = "failed"
            raise
        finally:
            elapsed_ms = (time.perf_counter() - started_at) * 1000.0
            self._record_runtime_performance(
                service=service,
                operation="start",
                elapsed_ms=elapsed_ms,
                outcome=outcome,
            )

    def _await_prewarm_or_run(
        self,
        key: str,
        label: str,
        service: str,
        fallback: Callable[[], None],
        *,
        stale_cleanup: Callable[[], None] | None = None,
    ) -> None:
        self._raise_if_cancelled()
        job = self._prewarm_jobs.pop(key, None)
        if job is None:
            self._run_runtime_fallback(
                service=service,
                fallback=fallback,
                stale_cleanup=stale_cleanup,
            )
            self._raise_if_cancelled()
            return
        wait_started_at = time.perf_counter()
        wait_outcome = "completed"
        prewarm_error: Exception | None = None
        try:
            job.result()
        except OperationCancelledError:
            wait_outcome = "cancelled"
            raise
        except Exception as exc:
            wait_outcome = "failed"
            prewarm_error = exc
        finally:
            self._record_runtime_performance(
                service=service,
                operation="wait",
                elapsed_ms=(time.perf_counter() - wait_started_at) * 1000.0,
                outcome=wait_outcome,
            )
        if prewarm_error is not None:
            self._raise_if_cancelled()
            logger.warning(
                "%s prewarm failed; falling back to synchronous startup: %s",
                label,
                prewarm_error,
            )
            self._prewarm_progress(
                service=service,
                status="running",
                runtime_prewarm_status="failed",
                step_key=f"{key}_prewarm_failed",
                message=self._stage_tr(
                    "{label} 예열 실패. 해당 단계에서 다시 준비합니다."
                ).format(label=label),
                detail=str(prewarm_error),
            )
            self._run_runtime_fallback(
                service=service,
                fallback=fallback,
                stale_cleanup=stale_cleanup,
            )
        self._raise_if_cancelled()

    def _shutdown_prewarm_executor(self) -> None:
        executor = self._prewarm_executor
        self._prewarm_executor = None
        cancel_event = getattr(self, "_prewarm_cancel_event", None)
        if cancel_event is not None:
            cancel_event.set()
        self._runtime_resource_arbiter().cancel_generation()
        jobs = list(self._prewarm_jobs.values())
        # 컨테이너 사전 기동도 같은 실행기에 있다. 취소 대상에서 빠지면 teardown 이
        # 그 작업이 끝날 때까지 기다린다.
        container_job = getattr(self, "_ocr_container_prewarm_job", None)
        if container_job is not None:
            jobs.append(container_job)
            self._ocr_container_prewarm_job = None
        for job in jobs:
            job.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        self._prewarm_jobs.clear()

    def _shutdown_managed_runtimes(
        self,
        *,
        context: str = "batch cleanup",
        raise_on_failure: bool = False,
        preserve_sleeping_paddle: bool = False,
        ocr_service: str = "ocr",
    ) -> None:
        runtime_managers = (
            (
                "OCR",
                getattr(self.main_page, "local_ocr_runtime_manager", None),
                LocalOCRRuntimeManager,
            ),
            (
                "Gemma",
                getattr(self.main_page, "local_translation_runtime_manager", None),
                LocalGemmaRuntimeManager,
            ),
        )
        failures: list[Exception] = []
        for label, runtime_manager, manager_type in runtime_managers:
            if not isinstance(runtime_manager, manager_type):
                continue
            try:
                self._shutdown_runtime_with_retry(
                    label,
                    runtime_manager,
                    context=context,
                    raise_on_failure=True,
                    release_for_handoff=(
                        preserve_sleeping_paddle and label == "OCR"
                    ),
                    service=(ocr_service if label == "OCR" else "gemma"),
                    allow_foreign_owner_teardown=bool(failures),
                    cancellable=False,
                )
            except Exception as exc:
                failures.append(exc)
        if raise_on_failure and failures:
            raise failures[0]

    def _shutdown_runtime_with_retry(
        self,
        label: str,
        runtime_manager: Any,
        *,
        context: str,
        raise_on_failure: bool,
        release_for_handoff: bool = False,
        service: str = "",
        allow_foreign_owner_teardown: bool = False,
        cancellable: bool = True,
    ) -> None:
        service = str(service or label or "runtime").strip().lower() or "runtime"
        # 실행 도중의 핸드오프는 사용자가 취소하면 멈춰야 한다. 반대로 종료 정리는
        # 취소 신호가 이미 켜진 뒤에 돌기 때문에, 같은 검사기를 쓰면 정리가 스스로를
        # 취소하고 컨테이너와 GPU 를 남긴다.
        cancel_checker = (
            self._prewarm_cancel_checker
            if cancellable
            else self._cleanup_cancel_checker
        )
        self._record_runtime_transition(
            service=service,
            to_state="releasing",
        )
        self._sample_performance_resources(f"{service}_release_start")
        last_error: Exception | None = None
        release_before = query_cuda_handoff_metrics()
        for attempt in range(2):
            started_at = time.perf_counter()
            release = getattr(runtime_manager, "release_for_handoff", None)
            used_handoff_release = (
                release_for_handoff
                and label == "OCR"
                and callable(release)
            )
            target_state = (
                RuntimeModelState.SLEEPING
                if used_handoff_release
                else RuntimeModelState.STOPPED
            )
            try:
                router_active = self._router_runtime_is_active(runtime_manager)
                with self._runtime_resource_arbiter().model_release(
                    service,
                    target_state=target_state,
                    allow_foreign_owner_teardown=allow_foreign_owner_teardown,
                ) as release_context:
                    if used_handoff_release:
                        if router_active:
                            release_report = release(
                                resource_arbiter=self._runtime_resource_arbiter(),
                                runtime_service=service,
                                cancel_checker=cancel_checker,
                            )
                        else:
                            release_report = release()
                        if (
                            isinstance(release_report, dict)
                            and str(release_report.get("runtime_state") or "")
                            == "stopped"
                        ):
                            release_context.target_state = (
                                RuntimeModelState.STOPPED
                            )
                    else:
                        if router_active:
                            release_report = runtime_manager.shutdown(
                                resource_arbiter=self._runtime_resource_arbiter(),
                                runtime_service=service,
                                cancel_checker=cancel_checker,
                                allow_foreign_owner_teardown=(
                                    allow_foreign_owner_teardown
                                ),
                            )
                        else:
                            release_report = runtime_manager.shutdown()
                    gate = self._verify_managed_runtime_gpu_release(
                        service,
                        release_report,
                        before=release_before,
                    )
                    self._handle_unconfirmed_gpu_release(service, gate)
                elapsed_ms = (time.perf_counter() - started_at) * 1000.0
                completed_state = release_context.target_state.value
                self._record_runtime_performance(
                    service=service,
                    operation="release",
                    elapsed_ms=elapsed_ms,
                )
                self._record_runtime_transition(
                    service=service,
                    to_state=completed_state,
                    elapsed_ms=elapsed_ms,
                )
                self._sample_performance_resources(
                    f"{service}_release_end"
                )
                return
            except Exception as exc:
                self._record_runtime_performance(
                    service=service,
                    operation="release",
                    elapsed_ms=(time.perf_counter() - started_at) * 1000.0,
                    outcome="failed",
                )
                last_error = exc
                logger.warning(
                    "Failed to stop managed %s runtime during %s%s.",
                    label,
                    context,
                    "; retrying once" if attempt == 0 else "",
                    exc_info=True,
                )
        self._record_runtime_transition(
            service=service,
            to_state="release_failed",
            outcome="failed",
        )
        if raise_on_failure and last_error is not None:
            raise last_error

    def _start_ocr_prewarm(
        self,
        policy: dict[str, Any],
        *,
        cache_miss_confirmed: bool = False,
    ) -> None:
        runtime_manager = getattr(self.main_page, "local_ocr_runtime_manager", None)
        if not isinstance(runtime_manager, LocalOCRRuntimeManager):
            return
        engine_key = str(policy["primary_ocr_engine"])
        if engine_key in _NATIVE_WORKER_OCR_KEYS:
            return
        settings_page = self._settings_page()
        persistent_cache_requested = bool(
            engine_key == "PaddleOCR VL"
            and settings_page.get_paddleocr_vl_settings().get(
                "persistent_cache_enabled",
                True,
            )
        )
        if not cache_miss_confirmed and persistent_cache_requested:
            return

        project_store = getattr(self, "_project_checkpoint_store", None)
        if (
            not cache_miss_confirmed
            and engine_key in {"PaddleOCR VL", "PaddleOCR VL Spotting"}
            and project_store is not None
        ):
            try:
                page_keys = list(
                    getattr(self, "_project_checkpoint_page_keys", []) or []
                )
                if page_keys and all(
                    project_store.has_stage_record(page_key, "ocr")
                    or project_store.has_stage_record(
                        page_key,
                        "detection",
                    )
                    for page_key in page_keys
                ):
                    return
                if not page_keys and project_store.has_stage_records("ocr"):
                    return
            except Exception:
                logger.warning(
                    "Project checkpoint prewarm probe failed open; OCR startup "
                    "will be resolved after cache lookup.",
                    exc_info=True,
                )
                return
        service = self._ocr_runtime_service_name(engine_key)
        self._start_prewarm(
            "ocr",
            "OCR",
            service,
            lambda: runtime_manager.ensure_engine(
                engine_key,
                settings_page,
                progress_callback=self._runtime_progress_callback(),
                cancel_checker=self._prewarm_cancel_checker,
                resource_arbiter=self._runtime_resource_arbiter(),
                runtime_service=service,
            ),
            stale_cleanup=lambda: self._managed_runtime_stale_cleanup(
                service,
                runtime_manager,
            ),
        )

    def _plan_detected_page_ocr_prewarm(
        self,
        ctx: StagePageContext,
        policy: dict[str, Any],
        *,
        index: int,
        total_images: int,
    ) -> None:
        """Start Paddle only after a detected page proves a cache miss.

        Unrelated rows in the persistent OCR database do not prove that the
        current folder is cached. Planning each page as detection completes
        preserves all-hit zero-runtime behavior while overlapping the first
        real miss with detection of the remaining pages.
        """

        if (
            ctx.failed_stage
            or ctx.no_text_detected
            or not ctx.blk_list
            or "ocr" in getattr(self, "_prewarm_jobs", {})
        ):
            return
        engine_key = str(policy.get("primary_ocr_engine", ""))
        if engine_key not in {"PaddleOCR VL", "PaddleOCR VL Spotting"}:
            return
        runtime_manager = getattr(
            self.main_page,
            "local_ocr_runtime_manager",
            None,
        )
        if not isinstance(runtime_manager, LocalOCRRuntimeManager):
            return

        settings_page = self._settings_page()
        paddle_settings = (
            settings_page.get_paddleocr_vl_settings()
            if engine_key == "PaddleOCR VL"
            else settings_page.get_paddleocr_vl_spotting_settings()
        )
        if not self._ocr_cache_identity_available():
            self._start_ocr_prewarm(
                policy,
                cache_miss_confirmed=True,
            )
            return
        persistent_cache_requested = bool(
            engine_key == "PaddleOCR VL"
            and paddle_settings.get("persistent_cache_enabled", True)
        )
        project_cache_requested = (
            getattr(self, "_project_checkpoint_store", None) is not None
        )
        if not persistent_cache_requested and not project_cache_requested:
            self._start_ocr_prewarm(
                policy,
                cache_miss_confirmed=True,
            )
            return

        self._canonicalize_ocr_inputs([ctx])
        runtime_identity = dict(
            getattr(self, "_paddleocr_cache_identity", None) or {}
        ) or None
        if runtime_identity is None:
            runtime_identity = self._stable_ocr_cache_identity(
                runtime_manager.get_ocr_cache_identity(engine_key, settings_page)
            )
        if runtime_identity is None:
            self._emit_benchmark_event(
                "ocr_prewarm_decision",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                decision="start",
                reason="runtime_identity_unavailable",
            )
            self._start_ocr_prewarm(
                policy,
                cache_miss_confirmed=True,
            )
            return
        self._paddleocr_cache_identity = self._stable_ocr_cache_identity(
            runtime_identity
        )

        if project_cache_requested:
            self._prepare_project_ocr_hits(
                [ctx],
                policy,
                runtime_identity,
            )
            if ctx.project_ocr_hit is not None:
                self._emit_benchmark_event(
                    "ocr_prewarm_decision",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    decision="defer",
                    reason="project_checkpoint_hit",
                )
                return

        requires_runtime = True
        if persistent_cache_requested:
            requires_runtime = self._prepare_paddleocr_cache_plans(
                [ctx],
                policy,
                runtime_identity,
            )
        if ctx.failed_stage:
            self._emit_benchmark_event(
                "ocr_prewarm_decision",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                decision="defer",
                reason="cache_plan_failed",
            )
            return
        self._emit_benchmark_event(
            "ocr_prewarm_decision",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            decision="start" if requires_runtime else "defer",
            reason=(
                "persistent_cache_miss"
                if requires_runtime and persistent_cache_requested
                else (
                    "project_checkpoint_miss"
                    if requires_runtime
                    else "persistent_cache_hit"
                )
            ),
        )
        if requires_runtime:
            self._start_ocr_prewarm(
                policy,
                cache_miss_confirmed=True,
            )

    def _await_ocr_runtime(self, policy: dict[str, Any]) -> None:
        runtime_manager = getattr(self.main_page, "local_ocr_runtime_manager", None)
        if not isinstance(runtime_manager, LocalOCRRuntimeManager):
            return
        settings_page = self._settings_page()
        engine_key = str(policy["primary_ocr_engine"])
        if engine_key in _NATIVE_WORKER_OCR_KEYS:
            return
        service = self._ocr_runtime_service_name(engine_key)
        self._await_prewarm_or_run(
            "ocr",
            "OCR",
            service,
            lambda: runtime_manager.ensure_engine(
                engine_key,
                settings_page,
                progress_callback=self._runtime_progress_callback(),
                cancel_checker=self._prewarm_cancel_checker,
                resource_arbiter=self._runtime_resource_arbiter(),
                runtime_service=service,
            ),
            stale_cleanup=lambda: self._managed_runtime_stale_cleanup(
                service,
                runtime_manager,
            ),
        )
        self._sample_performance_resources(f"{service}_model_ready")

    @staticmethod
    def _ocr_runtime_service_name(engine_key: str) -> str:
        return {
            "PaddleOCR VL": "paddleocr_vl",
            "PaddleOCR VL Spotting": "paddleocr_vl_spotting",
            "HunyuanOCR": "hunyuanocr",
            "MangaLMM": "mangalmm",
        }.get(str(engine_key), str(engine_key).lower().replace(" ", "_"))

    def _start_ocr_container_prewarm(self, policy: dict[str, Any]) -> None:
        """OCR Router 컨테이너만 검출 sweep 과 겹쳐 미리 띄운다.

        모델 적재는 지금처럼 검출이 끝난 뒤에 한다. PR #242 가 예열을 검출 뒤로 미룬
        이유는 검출기의 ONNX 세션이 **모델 적재** baseline 에 섞이는 것이었는데,
        Router v2 는 `--no-models-autoload` 로 떠서 컨테이너 기동만으로는 어떤 모델도
        올리지 않는다. 그래서 이 부분만 앞으로 당길 수 있다.
        """

        if getattr(self, "_ocr_container_prewarm_job", None) is not None:
            return
        runtime_manager = getattr(self.main_page, "local_ocr_runtime_manager", None)
        if not isinstance(runtime_manager, LocalOCRRuntimeManager):
            return
        prepare = getattr(runtime_manager, "prepare_engine_container", None)
        if not callable(prepare):
            return
        engine_key = str(policy.get("primary_ocr_engine", "") or "")
        if not engine_key or engine_key in _NATIVE_WORKER_OCR_KEYS:
            return
        settings_page = self._settings_page()
        service = self._ocr_runtime_service_name(engine_key)

        def runner() -> bool:
            if self._prewarm_cancel_checker():
                return False
            try:
                return bool(
                    prepare(
                        engine_key,
                        settings_page,
                        resource_arbiter=self._runtime_resource_arbiter(),
                        runtime_service=service,
                        cancel_checker=self._prewarm_cancel_checker,
                    )
                )
            except OperationCancelledError:
                return False
            except Exception:
                # 컨테이너 사전 기동은 최적화일 뿐이다. 정식 경로가 처리한다.
                logger.info(
                    "OCR Router 컨테이너 사전 기동이 예외로 끝났습니다. 계속 진행합니다.",
                    exc_info=True,
                )
                return False

        self._ocr_container_prewarm_job = self._ensure_prewarm_executor().submit(runner)

    def _await_ocr_container_prewarm(self) -> None:
        """컨테이너 기동이 끝난 뒤에 모델 적재로 넘어간다.

        같은 코디네이터를 두 스레드가 동시에 만지지 않게 한다. 여기까지 오면 검출
        sweep 이 이미 지났으므로 대개 즉시 반환한다.
        """

        job = getattr(self, "_ocr_container_prewarm_job", None)
        if job is None:
            return
        self._ocr_container_prewarm_job = None
        try:
            prepared = bool(job.result())
        except Exception:
            logger.info(
                "OCR Router 컨테이너 사전 기동 결과를 읽지 못했습니다.",
                exc_info=True,
            )
            return
        if prepared:
            self._emit_benchmark_event("ocr_container_prewarm", prepared=True)

    def _start_gemma_page_cache_prefetch(self) -> None:
        """Gemma GGUF 를 호스트 페이지 캐시로 미리 끌어올린다.

        OCR sweep(실측 71초)과 겹쳐 돌린다. 디스크에서 RAM 으로만 옮기므로 OCR 이 쥔
        VRAM 과 다투지 않는다. 실측으로 캐시 미적중 읽기가 8초이고, 이후 Gemma 적재가
        44초에서 재실행 수준(약 5초)으로 내려간다.
        """

        if getattr(self, "_gemma_prefetch_job", None) is not None:
            return
        runtime_manager = getattr(
            self.main_page,
            "local_translation_runtime_manager",
            None,
        )
        if not isinstance(runtime_manager, LocalGemmaRuntimeManager):
            return
        settings_page = self._settings_page()

        def runner() -> dict[str, Any]:
            if self._prewarm_cancel_checker():
                return {"performed": False, "reason": "cancelled"}
            try:
                return runtime_manager.prefetch_model_into_page_cache(
                    settings_page,
                    cancel_checker=self._prewarm_cancel_checker,
                )
            except Exception:
                # 프리페치는 최적화일 뿐이다. 실패가 배치를 멈춰서는 안 된다.
                logger.info(
                    "Gemma 페이지 캐시 프리페치가 예외로 끝났습니다. 계속 진행합니다.",
                    exc_info=True,
                )
                return {"performed": False, "reason": "exception"}

        if getattr(self, "_page_cache_executor", None) is None:
            self._page_cache_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="ct-page-cache",
            )
        self._gemma_prefetch_job = self._page_cache_executor.submit(runner)

    def _await_gemma_page_cache_prefetch(self) -> None:
        """프리페치가 끝난 뒤에 Gemma 적재를 시작한다.

        같은 파일을 프리페치와 mmap 이 동시에 읽으면 디스크를 두 배로 두드린다.
        여기까지 오면 OCR sweep 이 이미 지났으므로 대개 즉시 반환한다.
        """

        job = getattr(self, "_gemma_prefetch_job", None)
        if job is None:
            return
        self._gemma_prefetch_job = None
        try:
            result = job.result()
        except Exception:
            logger.info("Gemma 페이지 캐시 프리페치 결과를 읽지 못했습니다.", exc_info=True)
            return
        if isinstance(result, dict) and result.get("performed"):
            self._emit_benchmark_event(
                "gemma_page_cache_prefetch",
                prefetch_elapsed_sec=float(result.get("elapsed_sec", 0.0) or 0.0),
                prefetch_model_bytes=int(result.get("model_bytes", 0) or 0),
            )

    def _shutdown_page_cache_executor(self) -> None:
        # 정리는 어떤 상황에서도 실패하면 안 된다. 생성자를 거치지 않은 객체에서도
        # 안전하도록 속성 존재를 가정하지 않는다.
        cancel_event = getattr(self, "_prewarm_cancel_event", None)
        if cancel_event is not None:
            cancel_event.set()
        executor = getattr(self, "_page_cache_executor", None)
        self._page_cache_executor = None
        self._gemma_prefetch_job = None
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    @staticmethod
    def _render_worker_count() -> int:
        """렌더 워커 수. 기본 1이며 ``CT_RENDER_WORKERS`` 로만 바꾼다.

        렌더를 융합한 근거는 "렌더 약 300ms 가 인페인팅 1.28s 뒤에 숨는다" 였다.
        실측 366장 실행에서 렌더는 페이지당 **2.31초**였고, 워커가 하나뿐이라
        14.1분의 직렬 작업이 됐다. 즉 그 전제는 더 이상 성립하지 않는다.

        그렇다고 기본값을 올리지는 않는다. 렌더가 Qt 스레드를 벗어나면
        `scene.render()` 가 **예외도 경고도 없이** 빈 이미지를 만든다
        (`pipeline/render_pool.py` 참고). 워커를 늘렸을 때 같은 종류의 조용한
        실패가 없다는 것은 렌더 결과 픽셀로 확인해야 하며, 그 확인 전에는
        기본값을 바꾸지 않는다. 이 환경변수는 그 A/B 를 할 수 있게 열어둔 것이다.
        """

        raw = str(os.environ.get("CT_RENDER_WORKERS", "") or "").strip()
        if not raw:
            return 1
        try:
            value = int(raw)
        except ValueError:
            logger.warning("Ignoring a non-numeric CT_RENDER_WORKERS: %r", raw)
            return 1
        if value < 1 or value > 8:
            logger.warning("Ignoring an out-of-range CT_RENDER_WORKERS: %d", value)
            return 1
        return value

    def _ensure_render_executor(self) -> QtRenderPool:
        if self._render_executor is None:
            # plain Python 스레드가 아니라 Qt 스레드여야 한다. 이유는
            # `pipeline/render_pool.py` 의 모듈 주석 참고 — 디스패처 없는
            # 스레드에서는 `scene.render()` 가 조용히 빈 이미지를 만든다.
            workers = self._render_worker_count()
            if workers > 1:
                logger.info("Running the render sweep with %d workers.", workers)
            self._render_executor = QtRenderPool(max_workers=workers)
        return self._render_executor

    def _shutdown_render_executor(self, *, raise_on_failure: bool = False) -> None:
        # 정리는 어떤 상황에서도 실패하면 안 된다. 생성자를 거치지 않은 객체에서도
        # 안전하도록 속성 존재를 가정하지 않는다.
        try:
            cancel_event = getattr(self, "_render_cancel_event", None)
            if cancel_event is not None:
                cancel_event.set()
            executor = getattr(self, "_render_executor", None)
            self._render_executor = None
            self._pending_render_jobs = []
            if executor is not None:
                executor.shutdown(wait=True)
        except Exception:
            logger.warning(
                "렌더 워커 실행기 정리 중 예외가 발생했습니다.",
                exc_info=True,
            )
            if raise_on_failure:
                raise

    def _warm_render_font_caches(self, render_settings: Any) -> None:
        """렌더 워커가 폰트 캐시(`modules/rendering/render.py`의 lru_cache 4개)를
        처음 만지는 순간이 파이프라인 스레드와 겹치지 않도록, sweep 시작 전에
        파이프라인 스레드에서 1회 워밍한다. 정확한 캐시 키 적중이 목적이 아니라
        Qt 폰트 서브시스템(QFontDatabase/QRawFont)의 최초 접근 경쟁 제거가
        목적이다."""
        try:
            _register_render_fallback_system_fonts()
            resolve_render_symbol_fallback_font_family()
            resolve_render_glyph_fallback_font_family(tuple(sorted(RENDER_NORMALIZABLE_GLYPHS)))
            font_family = str(getattr(render_settings, "font_family", "") or "")
            if font_family:
                _render_font_has_real_glyph(font_family, "A")
        except Exception:
            logger.debug("렌더 폰트 캐시 워밍이 예외로 끝났습니다. 계속 진행합니다.", exc_info=True)

    def _reserve_render_output_path(
        self,
        ctx: StagePageContext,
        *,
        export_settings: dict[str, Any],
        page_index: int,
        total_pages: int,
    ) -> tuple[str, str, str]:
        """`_write_final_render_export`의 경로 계산·예약을 파이프라인 스레드에서
        미리 끝낸다. 개별 이미지 모드의 `reserve_unique_path` 존재 검사(TOCTOU
        지점)가 여기서 끝나므로, 렌더 워커는 반환된 정확한 경로에 값만 쓴다."""
        page_base_name = os.path.splitext(os.path.basename(ctx.image_path))[0]
        series_dir = self.main_page.get_reserved_automatic_output_series_dir(
            ctx.directory,
            anchor_path=(
                self.main_page.image_files[0] if self.main_page.image_files else ctx.image_path
            ),
        )
        if is_single_archive_mode(export_settings):
            staging_dir = build_archive_staging_dir(series_dir, ctx.export_token)
            os.makedirs(staging_dir, exist_ok=True)
            output_format = str(
                export_settings.get(
                    "resolved_automatic_output_archive_image_format",
                    DEFAULT_OUTPUT_ARCHIVE_IMAGE_FORMAT,
                )
            )
            output_path = os.path.join(
                staging_dir,
                build_archive_page_file_name(page_index, total_pages, page_base_name, output_format),
            )
            return output_path, series_dir, output_format
        os.makedirs(series_dir, exist_ok=True)
        candidate = os.path.join(
            series_dir,
            build_output_file_name(page_base_name, "translated", ctx.image_path, export_settings),
        )
        output_path = reserve_unique_path(candidate)
        requested = str(
            export_settings.get("resolved_automatic_output_image_format", DEFAULT_OUTPUT_IMAGE_FORMAT)
        )
        output_format = resolve_individual_output_format(ctx.image_path, requested)
        return output_path, series_dir, output_format

    def _start_gemma_prewarm(self) -> None:
        runtime_manager = getattr(self.main_page, "local_translation_runtime_manager", None)
        if not isinstance(runtime_manager, LocalGemmaRuntimeManager):
            return
        settings_page = self._settings_page()
        self._start_prewarm(
            "gemma",
            "Gemma",
            "gemma",
            lambda: runtime_manager.ensure_server(
                settings_page,
                progress_callback=self._runtime_progress_callback(),
                cancel_checker=self._prewarm_cancel_checker,
                resource_arbiter=self._runtime_resource_arbiter(),
                runtime_service="gemma",
            ),
            stale_cleanup=lambda: self._managed_runtime_stale_cleanup(
                "gemma",
                runtime_manager,
            ),
        )

    def _await_gemma_runtime(self) -> None:
        runtime_manager = getattr(self.main_page, "local_translation_runtime_manager", None)
        if not isinstance(runtime_manager, LocalGemmaRuntimeManager):
            return
        settings_page = self._settings_page()
        self._await_prewarm_or_run(
            "gemma",
            "Gemma",
            "gemma",
            lambda: runtime_manager.ensure_server(
                settings_page,
                progress_callback=self._runtime_progress_callback(),
                cancel_checker=self._prewarm_cancel_checker,
                resource_arbiter=self._runtime_resource_arbiter(),
                runtime_service="gemma",
            ),
            stale_cleanup=lambda: self._managed_runtime_stale_cleanup(
                "gemma",
                runtime_manager,
            ),
        )
        self._sample_performance_resources("gemma_model_ready")

    def _set_current_image(self, image_path: str) -> None:
        try:
            self.main_page.curr_img_idx = self.main_page.image_files.index(image_path)
        except ValueError:
            pass

    def _source_lang_english(self, source_lang: str) -> str:
        snapshot = getattr(self, "_run_settings_snapshot", None)
        language_mapping = (
            snapshot.language_mapping if snapshot is not None else self.main_page.lang_mapping
        )
        return language_mapping.get(source_lang, source_lang)

    def _source_page_peak_bytes(self, ctx: StagePageContext) -> int:
        pixels = int(getattr(ctx, "source_pixel_count", 0) or 0)
        if pixels <= 0:
            ensure_path_materialized(ctx.image_path)
            width, height = inspect_image_dimensions(ctx.image_path)
            pixels = int(width) * int(height)
            ctx.source_pixel_count = pixels
        return math.ceil(
            pixels * ESTIMATED_PEAK_BYTES_PER_PIXEL / 0.70
        )

    def _record_memory_wait(self, result: Any) -> None:
        self._host_memory_wait_count = int(
            getattr(self, "_host_memory_wait_count", 0)
        ) + 1
        self._host_memory_wait_checks = int(
            getattr(self, "_host_memory_wait_checks", 0)
        ) + int(result.checks)
        self._host_memory_wait_seconds = float(
            getattr(self, "_host_memory_wait_seconds", 0.0)
        ) + float(result.waited_seconds)

    def _wait_for_page_headroom(
        self,
        required_bytes: int,
        *,
        stage: str,
    ) -> None:
        result = wait_for_host_memory_headroom(
            required_bytes,
            cancel_checker=self._is_cancelled,
        )
        self._record_memory_wait(result)
        if not result.ready:
            raise RuntimeError(
                f"Host memory remained insufficient for {stage} "
                f"({required_bytes} bytes required; "
                f"{result.snapshot.admission_available_bytes} bytes available)."
            )

    def _admit_source_image(self, ctx: StagePageContext) -> None:
        required_bytes = self._source_page_peak_bytes(ctx)
        pending = list(getattr(self, "_pending_render_jobs", []) or [])
        render_owner_bytes = sum(
            max(0, int(getattr(job, "buffer_bytes", 0) or 0))
            for job in pending
        )
        reserved_bytes = required_bytes + render_owner_bytes
        self._host_memory_admission_count = int(
            getattr(self, "_host_memory_admission_count", 0)
        ) + 1
        self._host_memory_estimated_peak_bytes = max(
            int(getattr(self, "_host_memory_estimated_peak_bytes", 0)),
            reserved_bytes,
        )
        self._host_memory_render_owner_count_peak = max(
            int(getattr(self, "_host_memory_render_owner_count_peak", 0)),
            len(pending),
        )
        self._host_memory_render_owner_bytes_considered = int(
            getattr(self, "_host_memory_render_owner_bytes_considered", 0)
        ) + render_owner_bytes

        snapshot = host_memory_snapshot()
        self._host_memory_admission_probe_count = int(
            getattr(self, "_host_memory_admission_probe_count", 0)
        ) + 1
        assessment = classify_memory_pressure(
            snapshot,
            reserved_bytes,
        )
        if assessment.pressure == "insufficient" and pending:
            self._drain_render_futures(block=True)
            pending.clear()
            gc.collect()
            snapshot = host_memory_snapshot()
            self._host_memory_admission_probe_count += 1
            assessment = classify_memory_pressure(snapshot, required_bytes)
        if assessment.pressure == "insufficient":
            try:
                self._wait_for_page_headroom(
                    required_bytes,
                    stage="source image decode",
                )
            except OperationCancelledError:
                raise
            except Exception as exc:
                raise _StageHostMemoryRetryExhaustedError(
                    "source image decode",
                    str(exc),
                ) from exc

    def _run_with_host_memory_retry(
        self,
        ctx: StagePageContext,
        stage: str,
        operation: Callable[[], Any],
    ) -> Any:
        try:
            return operation()
        except _StageHostMemoryRetryExhaustedError:
            raise
        except Exception as error:
            if classify_memory_error(error) != "host":
                raise
            root_error = error
            _clear_exception_tracebacks(root_error)

        self._drain_render_futures(block=True)
        self._release_source_image(ctx)
        gc.collect()
        required_bytes = self._source_page_peak_bytes(ctx)
        self._host_memory_retry_count = int(
            getattr(self, "_host_memory_retry_count", 0)
        ) + 1
        try:
            self._wait_for_page_headroom(required_bytes, stage=stage)
        except OperationCancelledError:
            raise
        except Exception as wait_error:
            raise _StageHostMemoryRetryExhaustedError(
                stage,
                f"Host memory recovery failed during {stage}: {wait_error}; "
                f"initial failure: {type(root_error).__name__}: {root_error}",
            ) from root_error
        try:
            return operation()
        except OperationCancelledError:
            raise
        except _StageHostMemoryRetryExhaustedError:
            raise
        except Exception as retry_error:
            _clear_exception_tracebacks(retry_error)
            if classify_memory_error(retry_error) == "host":
                raise _StageHostMemoryRetryExhaustedError(
                    stage,
                    f"Host memory retry failed during {stage}: "
                    f"{type(retry_error).__name__}: {retry_error}; "
                    f"initial failure: {type(root_error).__name__}: {root_error}",
                ) from retry_error
            raise retry_error from root_error

    def _memory_exhaustion_metrics(
        self,
        error: BaseException,
    ) -> dict[str, Any]:
        if not isinstance(error, _StageHostMemoryRetryExhaustedError):
            return {}
        self._host_memory_retry_exhausted_page_count = int(
            getattr(self, "_host_memory_retry_exhausted_page_count", 0)
        ) + 1
        return {
            "host_memory_retry_exhausted": True,
            "host_memory_retry_stage": error.stage,
        }

    def _load_page_contexts(self, image_list: list[str]) -> list[StagePageContext]:
        pages: list[StagePageContext] = []
        self._timestamp = build_export_timestamp()
        self._export_run_tokens = {}
        for image_path in image_list:
            state = self._ensure_page_state(image_path)
            existing_blocks = list(state.get("blk_list", []) or [])
            project_translation_snapshot = snapshot_project_translations(
                existing_blocks
            )
            try:
                project_render_blocks = snapshot_project_render_blocks(
                    existing_blocks
                )
                project_viewer_state = copy.deepcopy(
                    dict(state.get("viewer_state", {}) or {})
                )
            except Exception:
                logger.warning(
                    "Unable to snapshot the existing viewer state for %s; "
                    "render checkpoint lookup is disabled for this page.",
                    os.path.basename(image_path),
                    exc_info=True,
                )
                project_render_blocks = []
                project_viewer_state = {}
            snapshot = getattr(self, "_run_settings_snapshot", None)
            captured_languages = (
                snapshot.page_languages.get(image_path) if snapshot is not None else None
            )
            source_lang = str(
                captured_languages[0]
                if captured_languages is not None
                else state.get("source_lang", self.main_page.s_combo.currentText())
            )
            target_lang = str(
                captured_languages[1]
                if captured_languages is not None
                else state.get("target_lang", self.main_page.t_combo.currentText())
            )
            directory, archive_bname = resolve_export_directory(
                image_path,
                archive_info=self.main_page.file_handler.archive_info,
                source_records=getattr(self.main_page, "export_source_by_path", {}),
                project_file=getattr(self.main_page, "project_file", None),
                temp_dir=getattr(self.main_page, "temp_dir", None),
            )
            export_token = self._resolve_export_token(directory, self._timestamp, archive_bname)
            export_root = export_run_root(directory, export_token, archive_bname)
            pages.append(
                StagePageContext(
                    image_path=image_path,
                    image_name=os.path.basename(image_path),
                    source_lang=source_lang,
                    target_lang=target_lang,
                    directory=directory,
                    archive_bname=archive_bname,
                    export_token=export_token,
                    export_root=export_root,
                    project_translation_snapshot=project_translation_snapshot,
                    project_render_blocks=project_render_blocks,
                    project_viewer_state=project_viewer_state,
                )
            )
        return pages

    def _ensure_stage_policy(self, pages: list[StagePageContext]) -> dict[str, Any]:
        if not pages:
            raise RuntimeError("No pages selected for stage-batched processing.")
        source_lang_english = self._source_lang_english(pages[0].source_lang)
        policy = resolve_stage_batched_ocr_policy(
            STAGE_BATCHED_WORKFLOW_MODE,
            self._settings_page().get_tool_selection("ocr"),
            source_lang_english,
            self._settings_page().get_tool_selection("translator"),
        )
        if not policy.stage_batched_supported or policy.requires_sidecar_collection:
            reason = policy.unsupported_reason or "selector_or_sidecar_route_is_not_promoted"
            raise RuntimeError(
                f"Stage-Batched Pipeline is not supported for this OCR/translator combination: {reason}"
            )
        for ctx in pages[1:]:
            if self._source_lang_english(ctx.source_lang) != source_lang_english:
                raise RuntimeError("Stage-Batched Pipeline currently requires a single shared source language.")
            if ctx.target_lang != pages[0].target_lang:
                raise RuntimeError("Stage-Batched Pipeline currently requires a single shared target language.")
        return policy.to_dict()

    def _mark_page_failed(
        self,
        ctx: StagePageContext,
        *,
        index: int,
        total_images: int,
        stage: str,
        reason: str,
        detail: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        ctx.failed_stage = stage
        ctx.failed_reason = reason
        self.main_page.image_ctrl.update_processing_summary(
            ctx.image_path,
            {"last_failure_reason": reason},
        )
        self.main_page.image_ctrl.mark_processing_stage(ctx.image_path, stage, "failed", reason=reason)
        self._emit_benchmark_event(
            "page_failed",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            failed_stage=stage,
            reason=reason,
            **(extra or {}),
        )
        self.main_page.image_skipped.emit(
            ctx.image_path,
            stage,
            detail if detail is not None else reason,
        )
        # 실패한 페이지는 이후 스테이지가 모두 건너뛴다. 픽셀 데이터를 계속 붙들고
        # 있으면 한 페이지의 실패가 남은 배치 전체의 메모리를 갉아먹는다.
        self._release_page_buffers(ctx)

    def _detect_all(
        self,
        pages: list[StagePageContext],
        policy: dict[str, Any] | None = None,
    ) -> None:
        total_images = len(pages)
        settings_page = self._settings_page()
        snapshot = getattr(self, "_run_settings_snapshot", None)
        detector = (
            None
            if snapshot is not None
            else self.block_detection.block_detector_cache
        )
        checkpoint_store = getattr(self, "_project_checkpoint_store", None)

        for index, ctx in enumerate(pages):
            self._raise_if_cancelled()
            self._set_current_image(ctx.image_path)
            self.emit_progress(index, total_images, 0, 10, True, stage_name='detect-all')
            self._start_page_summary(ctx.image_path, ctx.source_lang, ctx.target_lang)
            self._log_page_start(index, total_images, ctx.image_path)
            self.main_page.image_ctrl.update_processing_summary(
                ctx.image_path,
                {"export_root": ctx.export_root},
            )
            self._emit_benchmark_event(
                "page_start",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                source_lang=ctx.source_lang,
                target_lang=ctx.target_lang,
            )
            self._emit_benchmark_event(
                "detect_start",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
            )

            try:
                with self._measure_performance(
                    stage="detect",
                    operation="image_decode",
                ):
                    self._admit_source_image(ctx)

                    def decode_source_page():
                        self._source_image_decode_count = int(
                            getattr(self, "_source_image_decode_count", 0)
                        ) + 1
                        image = self.main_page.image_ctrl.load_image(ctx.image_path)
                        if image is None:
                            ensure_path_materialized(ctx.image_path)
                            image = imk.read_image(ctx.image_path)
                        if image is None:
                            raise RuntimeError("source_reload_failed")
                        pixel_count = int(image.shape[0]) * int(image.shape[1])
                        with self._measure_performance(
                            stage="detect",
                            operation="decoded_hash",
                            workload={"page_pixel_count": pixel_count},
                        ):
                            source_sha256 = decoded_image_sha256(image)
                        return image, pixel_count, source_sha256

                    ctx.image, ctx.source_pixel_count, ctx.source_decoded_sha256 = (
                        self._run_with_host_memory_retry(
                            ctx,
                            "source image decode",
                            decode_source_page,
                        )
                    )
            except _StageHostMemoryRetryExhaustedError as exc:
                self._mark_page_failed(
                    ctx,
                    index=index,
                    total_images=total_images,
                    stage="detect",
                    reason=str(exc),
                    extra=self._memory_exhaustion_metrics(exc),
                )
                continue
            source_lang_english = self._source_lang_english(ctx.source_lang)
            detection_hit = None
            detection_identity = None
            if checkpoint_store is not None:
                ctx.project_checkpoint_page_key = project_checkpoint_page_key(
                    self.main_page,
                    ctx.image_path,
                )
                try:
                    detection_identity = self._with_run_settings_identity(
                        build_detection_identity(
                            settings_page,
                            source_lang_english=source_lang_english,
                        ),
                        "detect",
                    )
                    if detection_identity is not None:
                        ctx.detection_fingerprint = build_detection_fingerprint(
                            source_sha256=ctx.source_decoded_sha256,
                            identity=detection_identity,
                        )
                        detection_hit = lookup_detection_checkpoint(
                            checkpoint_store,
                            page_key=ctx.project_checkpoint_page_key,
                            fingerprint=ctx.detection_fingerprint,
                            source_sha256=ctx.source_decoded_sha256,
                            identity=detection_identity,
                        )
                except Exception:
                    logger.warning(
                        "Detection checkpoint lookup failed open for %s.",
                        ctx.image_name,
                        exc_info=True,
                    )
                    detection_identity = None

            if detection_hit is not None:
                ctx.blk_list = detection_hit.blocks
                ctx.precomputed_mask_details = (
                    detection_hit.precomputed_mask_details
                )
                ctx.detector_key = str(detection_identity.get("detector", ""))
                ctx.detector_engine = str(
                    detection_identity.get("engine", "")
                )
                ctx.detector_device = str(
                    detection_identity.get("device", "")
                )
                ctx.detection_checkpoint_status = "hit"
            else:
                if detector is None:
                    detector = TextBlockDetector(settings_page)
                    if snapshot is None:
                        self.block_detection.block_detector_cache = detector
                def detect_page():
                    source_image = (
                        ctx.image
                        if ctx.image is not None
                        else self._ensure_source_image(ctx)
                    )
                    with self._measure_performance(
                        stage="detect",
                        operation="model_inference",
                        workload={
                            "page_pixel_count": ctx.source_pixel_count,
                        },
                        service="detector",
                    ):
                        return detector.detect(source_image)

                try:
                    blk_list = self._run_with_host_memory_retry(
                        ctx,
                        "detector forward",
                        detect_page,
                    )
                except _StageHostMemoryRetryExhaustedError as exc:
                    self._mark_page_failed(
                        ctx,
                        index=index,
                        total_images=total_images,
                        stage="detect",
                        reason=str(exc),
                        extra=self._memory_exhaustion_metrics(exc),
                    )
                    continue
                self._raise_if_cancelled()
                ctx.precomputed_mask_details = detector.last_mask_details
                ctx.detector_key = (
                    detector.detector
                    or settings_page.get_tool_selection("detector")
                    or "RT-DETR-v2"
                )
                ctx.detector_engine = detector.last_engine_name or ""
                ctx.detector_device = (
                    detector.last_device
                    or resolve_device(
                        settings_page.is_gpu_enabled(),
                        backend="onnx",
                    )
                )
                rtl = source_lang_english == "Japanese"
                if blk_list:
                    get_best_render_area(blk_list, ctx.image)
                    ctx.blk_list = sort_blk_list(blk_list, rtl)
                else:
                    ctx.blk_list = []
                ctx.detection_checkpoint_status = (
                    "miss"
                    if checkpoint_store is not None
                    and detection_identity is not None
                    else "disabled"
                )
                if checkpoint_store is not None and detection_identity is not None:
                    try:
                        record_detection_checkpoint(
                            checkpoint_store,
                            page_key=ctx.project_checkpoint_page_key,
                            fingerprint=ctx.detection_fingerprint,
                            source_sha256=ctx.source_decoded_sha256,
                            identity=detection_identity,
                            blocks=ctx.blk_list,
                            precomputed_mask_details=ctx.precomputed_mask_details,
                        )
                    except Exception:
                        logger.warning(
                            "Detection checkpoint write failed open for %s.",
                            ctx.image_name,
                            exc_info=True,
                        )

            if checkpoint_store is not None:
                ctx.detection_structure_signature = (
                    detection_structure_signature(ctx.blk_list)
                )

            if ctx.blk_list:
                self._persist_detect_state(
                    ctx.image_path,
                    ctx.blk_list,
                    ctx.detector_key,
                    ctx.detector_engine,
                    ctx.image,
                )
                self._emit_benchmark_event(
                    "detect_end",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(ctx.blk_list or []),
                    detector_key=ctx.detector_key,
                    detector_engine=ctx.detector_engine,
                    cache_status=ctx.detection_checkpoint_status,
                    project_checkpoint_status=ctx.detection_checkpoint_status,
                )
                export_settings = self._effective_export_settings(settings_page)
                detector_overlay_path = self._write_detector_overlay_debug_image(
                    export_root=ctx.export_root,
                    archive_bname=ctx.archive_bname,
                    image_path=ctx.image_path,
                    image=ctx.image,
                    blk_list=ctx.blk_list,
                    export_settings=export_settings,
                )
                self._maybe_emit_preview_image(
                    index=index,
                    total=total_images,
                    image_path=ctx.image_path,
                    stage_key="detector_overlay",
                    stage_label="텍스트 감지",
                    export_settings=export_settings,
                    preferred_path=detector_overlay_path,
                )
                self._release_source_image(ctx)
                continue

            state = self._ensure_page_state(ctx.image_path)
            state["blk_list"] = []
            state.setdefault("viewer_state", {})["rectangles"] = []
            ctx.no_text_detected = True
            self.main_page.image_ctrl.mark_processing_stage(
                ctx.image_path,
                "detect",
                "completed",
                reason="no_text_detected",
                block_count=0,
            )
            self._write_inpaint_debug_exports(
                export_root=ctx.export_root,
                archive_bname=ctx.archive_bname,
                image_path=ctx.image_path,
                image=ctx.image,
                blk_list=[],
                export_settings=self._effective_export_settings(settings_page),
                raw_mask=None,
                final_mask=None,
                detector_key=ctx.detector_key,
                detector_engine=ctx.detector_engine,
                detector_device=ctx.detector_device,
                inpainter_key=settings_page.get_tool_selection("inpainter"),
                hd_strategy=settings_page.get_hd_strategy_settings().get("strategy", "Resize"),
                cleanup_stats={"applied": False, "component_count": 0, "block_count": 0},
                mask_details={
                    "mask_refiner": settings_page.get_mask_refiner_settings().get("mask_refiner", "ctd"),
                    "mask_inpaint_mode": settings_page.get_mask_refiner_settings().get("mask_inpaint_mode", ""),
                },
                inpainter_backend=get_inpainter_runtime(settings_page)["backend"],
            )
            ctx.page_ocr_metrics = self._ocr_quality_metrics(None)
            self._emit_benchmark_event(
                "detect_end",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                block_count=0,
                detector_key=ctx.detector_key,
                detector_engine=ctx.detector_engine,
                cache_status=ctx.detection_checkpoint_status,
                project_checkpoint_status=ctx.detection_checkpoint_status,
                skip_reason="no_text_detected",
                **ctx.page_ocr_metrics,
            )
            self._raise_if_cancelled()
            self._release_source_image(ctx)

    def _run_primary_ocr(self, ctx: StagePageContext, policy: dict[str, Any]) -> dict[str, Any]:
        self._ensure_source_image(ctx)
        self._record_source_unit_roster(ctx)
        settings_page = self._settings_page()
        source_lang_english = self._source_lang_english(ctx.source_lang)
        source_lang_code = language_codes.get(source_lang_english, "en")
        for blk in ctx.blk_list:
            blk.source_lang = source_lang_code
        device = resolve_device(settings_page.is_gpu_enabled())
        engine_key = str(policy["primary_ocr_engine"])
        cache_identity = self._ocr_result_cache_identity(engine_key, settings_page)
        cache_key = None
        if engine_key not in {"PaddleOCR VL", "PaddleOCR VL Spotting"} and (
            getattr(self, "_run_settings_snapshot", None) is None
            or cache_identity is not None
        ):
            cache_options = {"resolved_ocr_model": engine_key}
            if cache_identity is not None:
                cache_options["cache_identity"] = cache_identity
            cache_key = self.cache_manager._get_ocr_cache_key(
                ctx.image,
                ctx.source_lang,
                engine_key,
                device,
                **cache_options,
            )
        cache_status = "disabled" if cache_key is None and engine_key not in {
            "PaddleOCR VL", "PaddleOCR VL Spotting"
        } else "miss"
        attempt_count = 0
        page_profile: dict[str, Any] = {}
        engine_name = engine_key
        records = []
        raw_results: dict[str, dict[str, Any]] = {}
        project_checkpoint_hit = ctx.project_ocr_hit

        def snapshot_raw_results() -> None:
            nonlocal raw_results
            raw_results = {
                ensure_text_block_id(block): snapshot_raw_ocr_result(block)
                for block in ctx.blk_list
            }

        def attach_cancel_checker(
            engine,
            *,
            expected_cache_identity: str | None = None,
        ) -> None:
            setter = getattr(engine, "set_cancel_checker", None)
            if callable(setter):
                setter(getattr(self.main_page, "is_current_task_cancelled", None))
            runtime_manager = getattr(
                self.main_page,
                "local_ocr_runtime_manager",
                None,
            )
            lease_setter = getattr(engine, "set_inference_lease_factory", None)
            device = str(getattr(engine, "device", "cpu") or "cpu")
            if (
                isinstance(runtime_manager, LocalOCRRuntimeManager)
                and callable(lease_setter)
                and engine_key in _NATIVE_WORKER_OCR_KEYS
                and device != "cpu"
            ):
                lease_setter(
                    lambda: runtime_manager.router_inference_lease(
                        engine_key,
                        settings_page,
                        resource_arbiter=self._runtime_resource_arbiter(),
                        device=device,
                    )
                )
            elif (
                isinstance(runtime_manager, LocalOCRRuntimeManager)
                and callable(lease_setter)
                and runtime_manager.router_pair_for_engine(
                    engine_key,
                    settings_page,
                ) is not None
            ):
                lease_setter(
                    lambda: self._ocr_router_inference_lease(
                        runtime_manager,
                        engine_key,
                        settings_page,
                        device=device,
                        expected_cache_identity=expected_cache_identity,
                        expected_runtime_identity=(
                            self._paddleocr_cache_identity
                            if engine_key
                            in {"PaddleOCR VL", "PaddleOCR VL Spotting"}
                            else None
                        ),
                    )
                )

        def process_engine_image(engine) -> None:
            nonlocal cache_identity, cache_key, cache_status
            runtime_manager = getattr(
                self.main_page,
                "local_ocr_runtime_manager",
                None,
            )
            pair = (
                runtime_manager.router_pair_for_engine(engine_key, settings_page)
                if isinstance(runtime_manager, LocalOCRRuntimeManager)
                else None
            )
            if pair is not None and not callable(
                getattr(engine, "set_inference_lease_factory", None)
            ):
                with self._ocr_router_inference_lease(
                    runtime_manager,
                    engine_key,
                    settings_page,
                    device=str(getattr(engine, "device", "cpu") or "cpu"),
                    expected_cache_identity=cache_identity,
                    expected_runtime_identity=(
                        self._paddleocr_cache_identity
                        if engine_key
                        in {"PaddleOCR VL", "PaddleOCR VL Spotting"}
                        else None
                    ),
                ):
                    engine.process_image(ctx.image, ctx.blk_list)
                return
            if isinstance(runtime_manager, LocalOCRRuntimeManager) and engine_key in {
                "PaddleOCR VL", "PaddleOCR VL Spotting", "HunyuanOCR", "MangaLMM"
            }:
                identity = runtime_manager.get_ocr_cache_identity(
                    engine_key,
                    settings_page,
                    require_loaded=True,
                )
                if identity is None:
                    if engine_key in {"HunyuanOCR", "MangaLMM"}:
                        cache_identity = None
                        cache_key = None
                        cache_status = "disabled"
                else:
                    actual_cache_identity = self._ocr_cache_identity_from_runtime(
                        engine_key,
                        identity,
                    )
                    if actual_cache_identity is None:
                        cache_key = None
                        cache_status = "disabled"
                    if (
                        cache_identity is not None
                        and actual_cache_identity is not None
                        and actual_cache_identity != cache_identity
                    ):
                        raise _OCRRuntimeIdentityChangedError(
                            "ocr_runtime_identity_changed_before_dispatch"
                        )
                    if actual_cache_identity is None:
                        cache_identity = None
                        cache_key = None
                        cache_status = "disabled"
                    if (
                        cache_identity is None
                        and actual_cache_identity is not None
                        and self._ocr_cache_identity_available()
                        and engine_key in {"HunyuanOCR", "MangaLMM"}
                    ):
                        cache_identity = actual_cache_identity
                        cache_key = self.cache_manager._get_ocr_cache_key(
                            ctx.image,
                            ctx.source_lang,
                            engine_key,
                            device,
                            resolved_ocr_model=engine_key,
                            cache_identity=cache_identity,
                        )
                        cache_status = "miss"
                    self._record_actual_ocr_dispatch_identity(identity)
            engine.process_image(ctx.image, ctx.blk_list)

        paddle_plan = ctx.paddleocr_cache_plan
        paddle_engine = ctx.paddleocr_cache_engine
        if project_checkpoint_hit is not None:
            raw_results = copy.deepcopy(project_checkpoint_hit.raw_results)
            page_profile = dict(project_checkpoint_hit.page_profile or {})
            page_profile["project_checkpoint"] = {
                "status": "hit",
                "inference_count": 0,
                "http_request_count": 0,
            }
            apply_ocr_result_dictionary(
                ctx.blk_list,
                settings_page.get_ocr_result_dictionary_rules(),
            )
            attempt_count = max(1, int(project_checkpoint_hit.attempt_count))
            engine_name = (
                project_checkpoint_hit.engine_name
                or "PaddleOCRVLEngine"
            )
            cache_status = "hit"
        elif (
            isinstance(paddle_engine, PaddleOCRVLEngine)
            and paddle_plan is not None
        ):
            attach_cancel_checker(paddle_engine)
            paddle_engine.process_persistent_cache_plan(paddle_plan)
            records = paddle_engine.build_persistent_cache_records(paddle_plan)
            page_profile = dict(paddle_engine.last_page_profile or {})
            snapshot_raw_results()
            apply_ocr_result_dictionary(
                ctx.blk_list,
                settings_page.get_ocr_result_dictionary_rules(),
            )
            attempt_count = 1
            engine_name = paddle_engine.__class__.__name__
            if paddle_plan.lookup_disabled:
                cache_status = "disabled"
            elif paddle_plan.all_hit:
                cache_status = "hit"
            elif paddle_plan.hit_count:
                cache_status = "partial"
            else:
                cache_status = "refreshed"
        elif (
            engine_key
            not in {"PaddleOCR VL", "PaddleOCR VL Spotting"}
            and cache_key is not None
            and self.cache_manager._can_serve_all_blocks_from_ocr_cache(
                cache_key,
                ctx.blk_list,
            )
        ):
            self.cache_manager._apply_cached_ocr_to_blocks(cache_key, ctx.blk_list)
            snapshot_raw_results()
            apply_ocr_result_dictionary(ctx.blk_list, settings_page.get_ocr_result_dictionary_rules())
            cache_status = "hit"
            attempt_count = 1
        else:
            engine = OCRFactory.create_engine(
                settings_page,
                source_lang_english,
                engine_key,
                selected_ocr_mode=policy["normalized_ocr_mode"],
                **self._factory_cache_options(),
            )
            if engine_key in _NATIVE_WORKER_OCR_KEYS:
                engine = copy.copy(engine)
            attach_cancel_checker(
                engine,
                expected_cache_identity=cache_identity,
            )
            process_engine_image(engine)
            page_profile = dict(getattr(engine, "last_page_profile", {}) or {})
            snapshot_raw_results()
            apply_ocr_result_dictionary(ctx.blk_list, settings_page.get_ocr_result_dictionary_rules())
            if cache_key is not None and engine_key not in {
                "PaddleOCR VL",
                "PaddleOCR VL Spotting",
            }:
                self.cache_manager._cache_ocr_results(cache_key, ctx.blk_list)
            cache_status = "refreshed" if cache_key is not None else "disabled"
            attempt_count = 1
            engine_name = engine.__class__.__name__
            records = []

        quality = summarize_ocr_quality(ctx.blk_list)
        if (
            project_checkpoint_hit is None
            and engine_key != "PaddleOCR VL Spotting"
            and quality.get("low_quality", False)
            and not all_empty_blocks_are_rejected(ctx.blk_list)
        ):
            attempt_count += 1
            for blk in ctx.blk_list:
                blk.text = ""
                blk.texts = []
                blk.ocr_regions = []
            if (
                isinstance(paddle_engine, PaddleOCRVLEngine)
                and self._paddleocr_cache_identity is not None
                and self._paddleocr_cache_store is not None
            ):
                if paddle_plan is not None and not paddle_plan.requires_runtime:
                    self._await_ocr_runtime(policy)
                    runtime_manager = getattr(
                        self.main_page,
                        "local_ocr_runtime_manager",
                        None,
                    )
                    if isinstance(runtime_manager, LocalOCRRuntimeManager):
                        try:
                            actual_identity = runtime_manager.get_ocr_cache_identity(
                                engine_key,
                                settings_page,
                                require_loaded=True,
                            )
                        except OperationCancelledError:
                            raise
                        except Exception as exc:
                            raise _OCRRuntimeIdentityChangedError(
                                "ocr_runtime_identity_changed_after_page"
                            ) from exc
                        actual_cache_identity = self._stable_ocr_cache_identity(
                            actual_identity
                        )
                        if actual_cache_identity != self._paddleocr_cache_identity:
                            raise _OCRRuntimeIdentityChangedError(
                                "ocr_runtime_identity_changed_after_page"
                            )
                        self._record_actual_ocr_dispatch_identity(actual_identity)
                        self._paddleocr_cache_identity = actual_cache_identity
                retry_plan = paddle_engine.prepare_persistent_cache(
                    ctx.image,
                    ctx.blk_list,
                    self._paddleocr_cache_store,
                    self._paddleocr_cache_identity,
                    lookup=False,
                )
                paddle_engine.process_persistent_cache_plan(retry_plan)
                records = paddle_engine.build_persistent_cache_records(retry_plan)
                ctx.paddleocr_cache_plan = retry_plan
                page_profile = dict(paddle_engine.last_page_profile or {})
                engine = paddle_engine
            else:
                engine = OCRFactory.create_engine(
                    settings_page,
                    source_lang_english,
                    engine_key,
                    selected_ocr_mode=policy["normalized_ocr_mode"],
                    **self._factory_cache_options(),
                )
                attach_cancel_checker(engine)
                process_engine_image(engine)
                page_profile = dict(getattr(engine, "last_page_profile", {}) or {})
            snapshot_raw_results()
            apply_ocr_result_dictionary(ctx.blk_list, settings_page.get_ocr_result_dictionary_rules())
            if cache_key is not None and engine_key not in {
                "PaddleOCR VL",
                "PaddleOCR VL Spotting",
            }:
                self.cache_manager._cache_ocr_results(cache_key, ctx.blk_list)
            cache_status = "refreshed" if cache_key is not None else "disabled"
            quality = summarize_ocr_quality(ctx.blk_list)
            engine_name = engine.__class__.__name__

        if records and self._paddleocr_cache_store is not None:
            self._paddleocr_cache_store.store_records(records)

        checkpoint_blocks = ctx.blk_list
        ctx.blk_list, rejected_empty_blocks = drop_rejected_empty_ocr_blocks(ctx.blk_list)
        if rejected_empty_blocks:
            logger.info(
                "Dropped %d rejected empty OCR block(s) before stage-batched inpaint for %s.",
                len(rejected_empty_blocks),
                ctx.image_name,
            )
            quality = summarize_ocr_quality(ctx.blk_list)
            page_profile = dict(page_profile or {})
            page_profile["rejected_empty_dropped_block_count"] = len(rejected_empty_blocks)

        ctx.blk_list, embedded_ui_blocks = drop_embedded_ui_ocr_blocks(ctx.blk_list, ctx.image.shape)
        if embedded_ui_blocks:
            logger.info(
                "Dropped %d embedded UI OCR block(s) before stage-batched inpaint for %s.",
                len(embedded_ui_blocks),
                ctx.image_name,
            )
            quality = summarize_ocr_quality(ctx.blk_list)
            page_profile = dict(page_profile or {})
            page_profile["embedded_ui_dropped_block_count"] = len(embedded_ui_blocks)

        for block in ctx.blk_list:
            if remove_invisible_format_chars(str(getattr(block, "text", "") or "")).strip():
                continue
            finalize_ocr_processing_contract(block)
            if block.processing_action == PROCESSING_ACTION_TRANSLATE_INPAINT:
                assign_ocr_processing_contract(
                    block,
                    semantic_role=block.semantic_role,
                    processing_action=PROCESSING_ACTION_PRESERVE,
                    decision_source="ocr_no_translatable_text",
                    reasons=block.processing_decision_reasons,
                )

        routed_blocks = [
            *ctx.blk_list,
            *rejected_empty_blocks,
            *embedded_ui_blocks,
        ]
        ctx.ocr_processing_summary = finalize_ocr_processing_contracts(
            routed_blocks
        )
        self._record_source_output_relations(
            ctx,
            routed_blocks,
            output_observed=False,
        )
        rejected_ids = set()
        for block in rejected_empty_blocks:
            try:
                rejected_ids.add(ensure_text_block_id(block))
            except (AttributeError, TypeError):
                ctx.source_unit_mapping_reason_code = "block_identity_not_observed"
        embedded_ui_ids = set()
        for block in embedded_ui_blocks:
            try:
                embedded_ui_ids.add(ensure_text_block_id(block))
            except (AttributeError, TypeError):
                ctx.source_unit_mapping_reason_code = "block_identity_not_observed"
        for block in routed_blocks:
            try:
                block_id = ensure_text_block_id(block)
            except (AttributeError, TypeError):
                ctx.source_unit_mapping_reason_code = "block_identity_not_observed"
                continue
            empty_reason = str(getattr(block, "ocr_empty_reason", "") or "")
            text_class = str(getattr(block, "text_class", "") or "")
            if (
                block_id in embedded_ui_ids
                or empty_reason == OCR_EMPTY_REASON_EMBEDDED_UI_CLUSTER
            ):
                self._set_source_unit_status(
                    ctx,
                    block_id,
                    "intentionally_skipped",
                    "embedded_ui_cluster",
                )
            elif block_id in rejected_ids:
                if empty_reason == OCR_EMPTY_REASON_TEXT_FREE_NO_VISUAL_EVIDENCE or (
                    text_class == "text_free"
                    and empty_reason == OCR_EMPTY_REASON_NON_TEXT_RESPONSE
                ):
                    self._set_source_unit_status(
                        ctx,
                        block_id,
                        "preserved",
                        "text_free_ocr_review",
                    )
                else:
                    reason_code = (
                        "ocr_truncated"
                        if empty_reason
                        == PaddleOCRVLEngine.TRUNCATED_OCR_REASON
                        or str(getattr(block, "ocr_reject_reason", "") or "")
                        == PaddleOCRVLEngine.TRUNCATED_OCR_REASON
                        else "ocr_empty"
                    )
                    self._set_source_unit_status(
                        ctx,
                        block_id,
                        "failed",
                        reason_code,
                    )
            elif str(getattr(block, "processing_action", "") or "") == (
                PROCESSING_ACTION_PRESERVE
            ):
                self._set_source_unit_status(
                    ctx,
                    block_id,
                    "preserved",
                    str(
                        getattr(block, "processing_decision_source", "")
                        or "processing_action_preserve"
                    ),
                )
            elif str(getattr(block, "processing_action", "") or "") == (
                PROCESSING_ACTION_REVIEW
            ):
                self._set_source_unit_status(
                    ctx,
                    block_id,
                    "unjudged",
                    "ocr_review_required",
                )
            elif str(getattr(block, "processing_action", "") or "") == (
                PROCESSING_ACTION_TRANSLATE_INPAINT
            ):
                self._set_source_unit_status(
                    ctx,
                    block_id,
                    "unjudged",
                    "translation_not_observed",
                )
        page_profile = dict(page_profile or {})
        page_profile["ocr_processing_contract"] = dict(
            ctx.ocr_processing_summary
        )

        canonicalization = dict(ctx.ocr_canonicalization_summary or {})
        if canonicalization:
            page_profile = dict(page_profile or {})
            page_profile["exact_duplicate_canonicalization"] = {
                "input_block_count": int(
                    canonicalization.get("input_block_count", 0) or 0
                ),
                "canonical_block_count": int(
                    canonicalization.get("canonical_block_count", 0) or 0
                ),
                "duplicate_alias_count": int(
                    canonicalization.get("duplicate_alias_count", 0) or 0
                ),
            }

        metrics = self._ocr_quality_metrics(quality)
        return {
            "quality": quality,
            "metrics": metrics,
            "cache_status": cache_status,
            "attempt_count": attempt_count,
            "page_profile": page_profile,
            "engine_name": engine_name,
            "checkpoint_blocks": checkpoint_blocks,
            "raw_results": raw_results,
        }

    def _prepare_project_ocr_hits(
        self,
        pages: list[StagePageContext],
        policy: dict[str, Any],
        runtime_identity: dict[str, Any],
    ) -> None:
        store = getattr(self, "_project_checkpoint_store", None)
        engine_key = str(policy.get("primary_ocr_engine", ""))
        if not self._ocr_cache_identity_available():
            for ctx in pages:
                ctx.project_ocr_checkpoint_status = "disabled"
            return
        if store is None or engine_key not in {
            "PaddleOCR VL",
            "PaddleOCR VL Spotting",
        }:
            return
        if engine_key == "PaddleOCR VL":
            paddle_settings = (
                self._settings_page().get_paddleocr_vl_settings()
            )
        else:
            paddle_settings = (
                self._settings_page()
                .get_paddleocr_vl_spotting_settings()
            )
        for ctx in pages:
            if (
                ctx.failed_stage
                or ctx.no_text_detected
                or not ctx.detection_fingerprint
                or (
                    ctx.project_ocr_checkpoint_status in {"hit", "miss"}
                    and bool(ctx.project_ocr_identity)
                )
            ):
                continue
            try:
                identity = self._with_run_settings_identity(
                    build_project_ocr_identity(
                        detection_fingerprint=ctx.detection_fingerprint,
                        runtime_identity=runtime_identity,
                        policy=policy,
                        paddle_settings=paddle_settings,
                        source_lang_english=self._source_lang_english(ctx.source_lang),
                    ),
                    "ocr",
                )
                fingerprint = build_project_ocr_fingerprint(identity)
                ctx.project_ocr_identity = identity
                ctx.project_ocr_fingerprint = fingerprint
                hit = lookup_ocr_checkpoint(
                    store,
                    page_key=ctx.project_checkpoint_page_key,
                    fingerprint=fingerprint,
                    identity=identity,
                    detection_blocks=ctx.blk_list,
                    require_all_blocks=True,
                )
            except Exception:
                logger.warning(
                    "OCR project checkpoint lookup failed open for %s.",
                    ctx.image_name,
                    exc_info=True,
                )
                ctx.project_ocr_checkpoint_status = "disabled"
                continue
            if hit is None:
                ctx.project_ocr_checkpoint_status = "miss"
                continue
            ctx.project_ocr_hit = hit
            ctx.project_ocr_checkpoint_status = "hit"
            ctx.blk_list = hit.blocks

    def _record_project_ocr_result(
        self,
        ctx: StagePageContext,
        result: dict[str, Any],
    ) -> None:
        if not self._ocr_cache_identity_available():
            ctx.project_ocr_checkpoint_status = "disabled"
            return
        if (
            ctx.failed_stage
            or ctx.project_ocr_checkpoint_status == "hit"
            or not ctx.project_ocr_fingerprint
            or not ctx.project_ocr_identity
        ):
            return
        try:
            recorded = record_ocr_checkpoint(
                getattr(self, "_project_checkpoint_store", None),
                page_key=ctx.project_checkpoint_page_key,
                fingerprint=ctx.project_ocr_fingerprint,
                identity=ctx.project_ocr_identity,
                blocks=result["checkpoint_blocks"],
                raw_results=result.get("raw_results") or {},
                attempt_count=int(result.get("attempt_count", 0) or 0),
                engine_name=str(result.get("engine_name", "") or ""),
                page_profile=result.get("page_profile") or {},
            )
        except Exception:
            logger.warning(
                "OCR project checkpoint write failed open for %s.",
                ctx.image_name,
                exc_info=True,
            )
            ctx.project_ocr_checkpoint_status = "disabled"
            return
        if recorded:
            ctx.project_ocr_checkpoint_status = "stored"

    @staticmethod
    def _add_source_unit_outcome(
        ctx: StagePageContext,
        source_unit_id: object,
        source_image_path: str | None,
    ) -> None:
        unit_id = str(source_unit_id or "").strip()
        if not unit_id:
            return
        if ctx.source_unit_outcomes is None:
            ctx.source_unit_outcomes = {}
        row = ctx.source_unit_outcomes.setdefault(
            unit_id,
            {
                "source_unit_id": unit_id,
                "source_image_path": source_image_path,
                "source_image_name": (
                    os.path.basename(source_image_path)
                    if source_image_path
                    else None
                ),
                "status": "unjudged",
                "reason_code": "operation_not_observed",
                "output_unit_ids": [],
                "output_group_ids": [],
                "output_relation_status": "unavailable",
                "output_relation_reason_code": "output_relation_not_observed",
                "semantic_quality_status": "unjudged",
            },
        )
        if source_image_path and row.get("source_image_path") is None:
            row["source_image_path"] = source_image_path
            row["source_image_name"] = os.path.basename(source_image_path)

    @staticmethod
    def _record_source_unit_roster(ctx: StagePageContext) -> None:
        if ctx.source_unit_outcomes is not None or ctx.failed_stage:
            return
        ctx.source_unit_outcomes = {}
        for block in list(ctx.blk_list or []):
            try:
                identity = text_block_identity_map(
                    block,
                    default_image_path=ctx.image_path,
                )
            except (AttributeError, TypeError):
                ctx.source_unit_mapping_reason_code = (
                    "block_identity_not_observed"
                )
                continue
            source_units = identity["source_units"]
            if not source_units:
                ctx.source_unit_mapping_reason_code = (
                    "source_lineage_not_observed"
                )
            for source_unit in source_units:
                StageBatchedProcessor._add_source_unit_outcome(
                    ctx,
                    source_unit["block_id"],
                    source_unit["image_path"],
                )

    @staticmethod
    def _record_source_output_relations(
        ctx: StagePageContext,
        blocks: list[Any],
        *,
        output_observed: bool = True,
    ) -> None:
        if ctx.source_unit_outcomes is None:
            return
        for block in list(blocks or []):
            try:
                identity = text_block_identity_map(
                    block,
                    default_image_path=ctx.image_path,
                )
            except (AttributeError, TypeError):
                ctx.source_unit_mapping_reason_code = (
                    "block_identity_not_observed"
                )
                continue
            output_id = str(identity["output_unit_id"] or "")
            group_id = identity.get("output_group_id")
            source_units = identity["source_units"]
            if not source_units:
                ctx.source_unit_mapping_reason_code = (
                    "source_lineage_not_observed"
                )
            for source_unit in source_units:
                source_id = str(source_unit.get("block_id") or "").strip()
                if not source_id:
                    continue
                StageBatchedProcessor._add_source_unit_outcome(
                    ctx,
                    source_id,
                    source_unit.get("image_path"),
                )
                row = ctx.source_unit_outcomes[source_id]
                if not output_observed:
                    processing_ids = ctx.source_unit_processing_ids.setdefault(
                        source_id,
                        [],
                    )
                    if output_id and output_id not in processing_ids:
                        processing_ids.append(output_id)
                    continue
                output_ids = row["output_unit_ids"]
                if output_id not in output_ids:
                    output_ids.append(output_id)
                if group_id:
                    group_ids = row.setdefault("output_group_ids", [])
                    if group_id not in group_ids:
                        group_ids.append(group_id)
                row["output_relation_status"] = "observed"
                row["output_relation_reason_code"] = None

    @staticmethod
    def _set_source_unit_status(
        ctx: StagePageContext,
        block_id: str,
        status: str,
        reason_code: str | None = None,
    ) -> None:
        if ctx.source_unit_outcomes is None:
            return
        for source_unit_id, row in ctx.source_unit_outcomes.items():
            if (
                source_unit_id == block_id
                or block_id in row.get("output_unit_ids", [])
                or block_id
                in ctx.source_unit_processing_ids.get(source_unit_id, [])
            ):
                row["status"] = status
                row["reason_code"] = reason_code
                row["semantic_quality_status"] = "unjudged"

    @staticmethod
    def _record_source_unit_translation_results(
        ctx: StagePageContext,
        expected_blocks: list[Any],
        translated_blocks: list[Any],
    ) -> None:
        translated_by_id = {
            ensure_text_block_id(block): block
            for block in list(translated_blocks or [])
        }
        for block in list(expected_blocks or []):
            block_id = ensure_text_block_id(block)
            translated = translated_by_id.get(block_id)
            if translated is None:
                StageBatchedProcessor._set_source_unit_status(
                    ctx,
                    block_id,
                    "unjudged",
                    "translation_result_identity_not_observed",
                )
                continue
            translated_value = getattr(translated, "translation", "") or getattr(
                translated,
                "rich_text",
                "",
            )
            has_translation = (
                any(str(value or "").strip() for value in translated_value)
                if isinstance(translated_value, (list, tuple))
                else bool(str(translated_value or "").strip())
            )
            StageBatchedProcessor._set_source_unit_status(
                ctx,
                block_id,
                "translated" if has_translation else "failed",
                None if has_translation else "translation_output_missing",
            )

    @staticmethod
    def _canonicalize_ocr_inputs(pages: list[StagePageContext]) -> None:
        for ctx in pages:
            StageBatchedProcessor._record_source_unit_roster(ctx)
            if ctx.failed_stage or ctx.no_text_detected or not ctx.blk_list:
                continue
            canonical_blocks, summary = canonicalize_exact_duplicate_blocks(
                ctx.blk_list,
                source_identity=(
                    ctx.source_decoded_sha256
                    or ctx.project_checkpoint_page_key
                ),
            )
            ctx.blk_list = canonical_blocks
            ctx.ocr_canonicalization_summary = summary
            StageBatchedProcessor._record_source_output_relations(
                ctx,
                canonical_blocks,
                output_observed=False,
            )
            duplicate_count = int(summary.get("duplicate_alias_count", 0) or 0)
            if duplicate_count:
                logger.info(
                    "Canonicalized %d exact detector duplicate(s) before OCR for %s.",
                    duplicate_count,
                    ctx.image_name,
                )

    def _ocr_all(self, pages: list[StagePageContext], policy: dict[str, Any]) -> None:
        total_images = len(pages)
        settings_page = self._settings_page()
        runtime_manager = getattr(self.main_page, "local_ocr_runtime_manager", None)
        engine_key = str(policy["primary_ocr_engine"])
        self._canonicalize_ocr_inputs(pages)
        paddle_settings = (
            settings_page.get_paddleocr_vl_settings()
            if engine_key == "PaddleOCR VL"
            else (
                settings_page.get_paddleocr_vl_spotting_settings()
                if engine_key == "PaddleOCR VL Spotting"
                else {}
            )
        )
        persistent_cache_requested = (
            engine_key == "PaddleOCR VL"
            and bool(
                paddle_settings.get(
                    "persistent_cache_enabled",
                    True,
                )
            )
            and self._ocr_cache_identity_available()
        )
        defer_project_checkpoint_lookup = persistent_cache_requested
        cache_identity_required = self._ocr_cache_identity_available() and bool(
            persistent_cache_requested
            or getattr(self, "_project_checkpoint_store", None) is not None
        )
        runtime_identity = dict(
            getattr(self, "_paddleocr_cache_identity", None) or {}
        ) or None
        if (
            cache_identity_required
            and engine_key
            in {"PaddleOCR VL", "PaddleOCR VL Spotting"}
            and isinstance(runtime_manager, LocalOCRRuntimeManager)
        ):
            runtime_identity = self._stable_ocr_cache_identity(
                runtime_manager.get_ocr_cache_identity(engine_key, settings_page)
            )
            if runtime_identity is not None and not defer_project_checkpoint_lookup:
                self._prepare_project_ocr_hits(
                    pages,
                    policy,
                    runtime_identity,
                )

        def clear_project_ocr_lookup(ctx: StagePageContext) -> None:
            ctx.project_ocr_identity = {}
            ctx.project_ocr_fingerprint = ""
            ctx.project_ocr_hit = None
            ctx.project_ocr_checkpoint_status = "disabled"

        def has_project_miss() -> bool:
            return any(
                not ctx.failed_stage
                and not ctx.no_text_detected
                and ctx.project_ocr_hit is None
                and bool(ctx.blk_list)
                for ctx in pages
            )

        requires_runtime = has_project_miss()
        runtime_started = False
        defer_runtime_until_cache_miss = bool(
            persistent_cache_requested and runtime_identity is not None
        )
        if requires_runtime and not defer_runtime_until_cache_miss:
            self._await_ocr_runtime(policy)
            runtime_started = True
        if (
            cache_identity_required
            and engine_key
            in {"PaddleOCR VL", "PaddleOCR VL Spotting"}
            and runtime_identity is None
            and isinstance(runtime_manager, LocalOCRRuntimeManager)
            and has_project_miss()
        ):
            runtime_identity = self._stable_ocr_cache_identity(
                runtime_manager.get_ocr_cache_identity(engine_key, settings_page)
            )
            if runtime_identity is not None and not defer_project_checkpoint_lookup:
                self._prepare_project_ocr_hits(
                    pages,
                    policy,
                    runtime_identity,
                )

        processed_page_indices: set[int] = set()

        def fail_closed_runtime_identity_drift() -> None:
            reason = "ocr_runtime_identity_changed_after_page"
            for affected_index, affected_ctx in enumerate(pages):
                if affected_ctx.failed_stage:
                    continue
                if (
                    affected_index not in processed_page_indices
                    and not affected_ctx.blk_list
                    and affected_ctx.project_ocr_hit is None
                ):
                    continue
                self._mark_page_failed(
                    affected_ctx,
                    index=affected_index,
                    total_images=total_images,
                    stage="ocr",
                    reason=reason,
                    detail="",
                    extra=dict(affected_ctx.page_ocr_metrics or {}),
                )

        for index, ctx in enumerate(pages):
            self._raise_if_cancelled()
            if ctx.failed_stage:
                continue
            self._set_current_image(ctx.image_path)
            self.emit_progress(index, total_images, 2, 10, False, stage_name='ocr-all')
            if ctx.no_text_detected:
                self.main_page.image_ctrl.mark_processing_stage(
                    ctx.image_path,
                    "ocr",
                    "skipped",
                    reason="no_text_detected",
                )
                self._emit_benchmark_event(
                    "ocr_end",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=0,
                    project_checkpoint_status=(
                        ctx.project_ocr_checkpoint_status
                    ),
                    skip_reason="no_text_detected",
                    **ctx.page_ocr_metrics,
                )
                continue
            self._emit_benchmark_event(
                "ocr_start",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(ctx.blk_list or []),
            )
            try:
                if defer_project_checkpoint_lookup and runtime_identity is not None:
                    ctx_project_runtime = dict(
                        ctx.project_ocr_identity.get("runtime") or {}
                    )
                    if (
                        (ctx.project_ocr_identity or ctx.project_ocr_hit is not None)
                        and ctx_project_runtime != runtime_identity
                    ):
                        clear_project_ocr_lookup(ctx)
                    self._prepare_project_ocr_hits(
                        [ctx],
                        policy,
                        runtime_identity,
                    )
                if (
                    ctx.project_ocr_hit is None
                    and persistent_cache_requested
                    and runtime_identity is not None
                    and ctx.blk_list
                ):
                    page_requires_runtime = self._prepare_paddleocr_cache_plans(
                        [ctx],
                        policy,
                        runtime_identity,
                        index_offset=index,
                        total_images=total_images,
                    )
                    if ctx.failed_stage:
                        continue
                    if page_requires_runtime and not runtime_started:
                        self._await_ocr_runtime(policy)
                        runtime_started = True
                        if isinstance(runtime_manager, LocalOCRRuntimeManager):
                            actual_identity = runtime_manager.get_ocr_cache_identity(
                                engine_key,
                                settings_page,
                                require_loaded=True,
                            )
                            actual_cache_identity = self._stable_ocr_cache_identity(
                                actual_identity
                            )
                            if (
                                processed_page_indices
                                and
                                runtime_identity is not None
                                and actual_cache_identity is not None
                                and actual_cache_identity != runtime_identity
                            ):
                                fail_closed_runtime_identity_drift()
                                break
                            if actual_cache_identity != runtime_identity:
                                runtime_identity = actual_cache_identity
                                self._paddleocr_cache_identity = copy.deepcopy(
                                    runtime_identity
                                )
                                for pending_ctx in pages[index:]:
                                    pending_ctx.paddleocr_cache_plan = None
                                    pending_ctx.paddleocr_cache_engine = None
                                    clear_project_ocr_lookup(pending_ctx)
                                if runtime_identity is not None:
                                    self._prepare_project_ocr_hits(
                                        [ctx],
                                        policy,
                                        runtime_identity,
                                    )
                                    if ctx.failed_stage:
                                        continue
                                    if ctx.project_ocr_hit is None:
                                        self._prepare_paddleocr_cache_plans(
                                            [ctx],
                                            policy,
                                            runtime_identity,
                                            index_offset=index,
                                            total_images=total_images,
                                        )
                                        if ctx.failed_stage:
                                            continue
                page_had_ocr_input = bool(ctx.blk_list) or (
                    ctx.project_ocr_hit is not None
                )

                def run_page_ocr():
                    try:
                        return self._run_primary_ocr(ctx, policy)
                    finally:
                        self._release_source_image(ctx)

                result = self._run_with_host_memory_retry(
                    ctx,
                    "OCR forward",
                    run_page_ocr,
                )
                self._raise_if_cancelled()
                if persistent_cache_requested and runtime_identity is not None and page_had_ocr_input:
                    processed_page_indices.add(index)
                quality = result["quality"]
                self._log_ocr_quality(ctx.image_path, quality, int(result["attempt_count"]))
                if not ctx.blk_list or int(quality.get("non_empty", 0) or 0) <= 0:
                    ctx.blk_list = []
                    self._record_project_ocr_result(ctx, result)
                    ctx.no_text_detected = True
                    state = self._ensure_page_state(ctx.image_path)
                    state["blk_list"] = []
                    state.setdefault("viewer_state", {})["rectangles"] = []
                    self.main_page.image_ctrl.mark_processing_stage(
                        ctx.image_path,
                        "ocr",
                        "completed",
                        reason="no_text_detected",
                        cache_status=result["cache_status"],
                        attempt_count=int(result["attempt_count"]),
                        quality=quality,
                    )
                    ctx.page_ocr_metrics = dict(result["metrics"] or {})
                    self._emit_benchmark_event(
                        "ocr_end",
                        image_path=ctx.image_path,
                        image_index=index,
                        total_images=total_images,
                        block_count=0,
                        ocr_model=str(policy["primary_ocr_engine"]),
                        ocr_engine=result["engine_name"],
                        cache_status=result["cache_status"],
                        attempt_count=int(result["attempt_count"]),
                        ocr_page_profile=result["page_profile"],
                        project_checkpoint_status=(
                            ctx.project_ocr_checkpoint_status
                        ),
                        skip_reason="no_text_detected",
                        **ctx.page_ocr_metrics,
                    )
                    continue
                if quality.get("low_quality", False):
                    raise RuntimeError(quality.get("reason") or "OCR quality too low after retry.")
                self._record_project_ocr_result(ctx, result)
                device = resolve_device(settings_page.is_gpu_enabled())
                self._persist_ocr_state(
                    ctx.image_path,
                    ctx.blk_list,
                    settings_page.get_tool_selection("ocr"),
                    result["engine_name"],
                    device,
                    quality,
                    result["cache_status"],
                    int(result["attempt_count"]),
                )
                ctx.page_ocr_metrics = dict(result["metrics"] or {})
                self._emit_benchmark_event(
                    "ocr_end",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(ctx.blk_list or []),
                    ocr_model=str(policy["primary_ocr_engine"]),
                    ocr_engine=result["engine_name"],
                    cache_status=result["cache_status"],
                    attempt_count=int(result["attempt_count"]),
                    ocr_page_profile=result["page_profile"],
                    project_checkpoint_status=(
                        ctx.project_ocr_checkpoint_status
                    ),
                    **ctx.page_ocr_metrics,
                )
            except NativeOCRWorkerReleaseError:
                raise
            except _OCRRuntimeIdentityChangedError:
                fail_closed_runtime_identity_drift()
                break
            except OperationCancelledError:
                raise
            except Exception as exc:
                reason = str(exc)
                self._mark_page_failed(
                    ctx,
                    index=index,
                    total_images=total_images,
                    stage="ocr",
                    reason=reason,
                    detail="" if reason in _SOURCE_IMAGE_FAILURE_REASONS else None,
                    extra={
                        **self._memory_exhaustion_metrics(exc),
                        **dict(ctx.page_ocr_metrics or {}),
                    },
                )
            finally:
                ctx.paddleocr_cache_plan = None
                ctx.paddleocr_cache_engine = None

        if (
            isinstance(runtime_manager, LocalOCRRuntimeManager)
            and engine_key not in _NATIVE_WORKER_OCR_KEYS
        ):
            self._shutdown_runtime_with_retry(
                "OCR",
                runtime_manager,
                context="OCR-to-translate handoff",
                raise_on_failure=True,
                release_for_handoff=True,
                service=self._ocr_runtime_service_name(engine_key),
            )
        self._raise_if_cancelled()

    def _prepare_paddleocr_cache_plans(
        self,
        pages: list[StagePageContext],
        policy: dict[str, Any],
        runtime_identity: dict[str, Any],
        *,
        index_offset: int = 0,
        total_images: int | None = None,
    ) -> bool:
        settings_page = self._settings_page()
        store = self._get_paddleocr_cache_store()
        runtime_identity = self._stable_ocr_cache_identity(runtime_identity)
        self._paddleocr_cache_store = store
        self._paddleocr_cache_identity = dict(runtime_identity or {}) or None

        requires_runtime = False
        total_images = len(pages) if total_images is None else total_images
        for local_index, ctx in enumerate(pages):
            index = index_offset + local_index
            self._raise_if_cancelled()
            if (
                ctx.failed_stage
                or ctx.no_text_detected
                or ctx.project_ocr_hit is not None
            ):
                continue
            if (
                isinstance(ctx.paddleocr_cache_engine, PaddleOCRVLEngine)
                and ctx.paddleocr_cache_plan is not None
            ):
                requires_runtime = requires_runtime or bool(
                    ctx.paddleocr_cache_plan.requires_runtime
                )
                continue
            try:
                self._ensure_source_image(ctx)
                source_lang_english = self._source_lang_english(ctx.source_lang)
                source_lang_code = language_codes.get(source_lang_english, "en")
                for blk in ctx.blk_list:
                    blk.source_lang = source_lang_code
                engine = OCRFactory.create_engine(
                    settings_page,
                    source_lang_english,
                    "PaddleOCR VL",
                    selected_ocr_mode=policy["normalized_ocr_mode"],
                    **self._factory_cache_options(),
                )
                if not isinstance(engine, PaddleOCRVLEngine):
                    raise RuntimeError(
                        "PaddleOCR-VL persistent cache resolved an unexpected OCR engine."
                    )
                setter = getattr(engine, "set_cancel_checker", None)
                if callable(setter):
                    setter(
                        getattr(
                            self.main_page,
                            "is_current_task_cancelled",
                            None,
                        )
                    )
                plan = engine.prepare_persistent_cache(
                    ctx.image,
                    ctx.blk_list,
                    store,
                    runtime_identity,
                )
                ctx.paddleocr_cache_engine = engine
                ctx.paddleocr_cache_plan = plan
                requires_runtime = requires_runtime or plan.requires_runtime
            except OperationCancelledError:
                raise
            except Exception as exc:
                reason = str(exc)
                self._mark_page_failed(
                    ctx,
                    index=index,
                    total_images=total_images,
                    stage="ocr",
                    reason=reason,
                    detail="" if reason in _SOURCE_IMAGE_FAILURE_REASONS else None,
                    extra=dict(ctx.page_ocr_metrics or {}),
                )
            finally:
                self._release_source_image(ctx)
        return requires_runtime

    def _get_paddleocr_cache_store(self) -> OCRPersistentResultCache:
        settings_page = self._settings_page()
        cache_settings = settings_page.get_paddleocr_vl_settings()
        cache_limit = int(cache_settings.get("persistent_cache_limit", 50_000))
        store = getattr(
            self.main_page,
            "paddleocr_persistent_result_cache",
            None,
        )
        if not isinstance(store, OCRPersistentResultCache):
            store = OCRPersistentResultCache(result_cache_limit=cache_limit)
            self.main_page.paddleocr_persistent_result_cache = store
        else:
            store.configure_limit(cache_limit)
        return store

    def _ensure_inpainter(self):
        settings_page = self._settings_page()
        runtime = get_inpainter_runtime(settings_page)
        uses_cuda = str(runtime.get("device", "") or "").lower().startswith(
            "cuda"
        )
        if uses_cuda and not bool(
            getattr(self, "_inpainter_runtime_lease_held", False)
        ):
            self._runtime_resource_arbiter().acquire_external_model(
                "inpainter"
            )
            self._inpainter_runtime_lease_held = True
        self.inpainting._ensure_inpainter(settings_page=settings_page)
        if uses_cuda:
            self._runtime_resource_arbiter().mark_external_model_ready(
                "inpainter"
            )
        return runtime

    def _release_inpainter_runtime_lease(
        self,
        *,
        release_succeeded: bool,
    ) -> None:
        if not bool(getattr(self, "_inpainter_runtime_lease_held", False)):
            return
        self._runtime_resource_arbiter().release_external_model(
            "inpainter",
            release_succeeded=release_succeeded,
        )
        self._inpainter_runtime_lease_held = False

    def _inpaint_all(self, pages: list[StagePageContext]) -> None:
        active_pages = [
            ctx
            for ctx in pages
            if not ctx.failed_stage and not ctx.no_text_detected
        ]
        runtime_loaded = False
        try:
            runtime_loaded = self._inpaint_pages(pages)
        except BaseException as exc:
            if runtime_loaded or active_pages:
                try:
                    self._release_inpainter_before_render(
                        pages,
                        handoff_outcome="aborted",
                    )
                except Exception:
                    logger.warning(
                        "Failed to release inpainter resources after an "
                        "aborted inpaint stage.",
                        exc_info=True,
                    )
            if isinstance(exc, _PriorRenderBookkeepingError):
                raise exc.original.with_traceback(exc.original.__traceback__)
            raise
        if runtime_loaded:
            self._release_inpainter_before_render(pages)
        else:
            self._inpainter_release_gate = {
                "required": False,
                "observed": True,
                "status": "not-loaded",
                "elapsed_sec": 0.0,
            }
            self._emit_benchmark_event(
                "inpainter_release",
                handoff_policy="after-release",
                handoff_outcome="not-loaded",
                inpainter_release={"cached_inpainter_key": ""},
                inpainter_gpu_release_expected=False,
                inpainter_vram_release_required=False,
                inpainter_vram_release_observed=True,
                inpainter_vram_release_status="not-loaded",
                inpainter_vram_release_elapsed_sec=0.0,
            )
            self._release_inpainter_runtime_lease(
                release_succeeded=True,
            )

    def _finish_inpaint_page(
        self,
        ctx: StagePageContext,
        *,
        index: int,
        total_images: int,
        runtime: dict[str, Any],
        hd_strategy: str,
        export_settings: dict[str, Any],
    ) -> None:
        settings_page = self._settings_page()
        ctx.patches = self.inpainting.get_inpainted_patches(
            ctx.mask,
            ctx.inpaint_input_img,
        )
        self.main_page.patches_processed.emit(ctx.patches, ctx.image_path)
        self.main_page.image_ctrl.update_processing_summary(
            ctx.image_path,
            {
                "inpainter": settings_page.get_tool_selection("inpainter"),
                "hd_strategy": hd_strategy,
                "cleanup_applied": bool(
                    ctx.cleanup_stats.get("applied", False)
                ),
                "cleanup_component_count": int(
                    ctx.cleanup_stats.get("component_count", 0) or 0
                ),
                "cleanup_block_count": int(
                    ctx.cleanup_stats.get("block_count", 0) or 0
                ),
                "inpaint_project_checkpoint_status": (
                    ctx.project_inpaint_checkpoint_status
                ),
                "inpaint_runtime_diagnostics": dict(
                    ctx.inpaint_diagnostics or {}
                ),
            },
        )
        cleaned_output_path = self._write_inpainted_debug_image(
            export_root=ctx.export_root,
            archive_bname=ctx.archive_bname,
            image_path=ctx.image_path,
            cleaned_image=ctx.inpaint_input_img,
            export_settings=export_settings,
        )
        self.main_page.image_ctrl.update_processing_summary(
            ctx.image_path,
            {"cleaned_image_path": cleaned_output_path},
        )
        debug_paths = self._write_inpaint_debug_exports(
            export_root=ctx.export_root,
            archive_bname=ctx.archive_bname,
            image_path=ctx.image_path,
            image=ctx.image,
            blk_list=ctx.blk_list,
            export_settings=export_settings,
            raw_mask=ctx.raw_mask,
            final_mask=ctx.mask,
            detector_key=ctx.detector_key,
            detector_engine=ctx.detector_engine,
            detector_device=ctx.detector_device,
            inpainter_key=str(runtime.get("key", "") or ""),
            hd_strategy=hd_strategy,
            cleanup_stats=ctx.cleanup_stats,
            mask_details=ctx.mask_details,
            inpainter_backend=str(runtime.get("backend", "") or ""),
            inpaint_runtime_diagnostics=ctx.inpaint_diagnostics,
        )
        for stage_key, stage_label, preferred_path in (
            ("raw_mask", "원본 마스크", debug_paths.get("raw_mask", "")),
            (
                "mask_overlay",
                "마스크 오버레이",
                debug_paths.get("mask_overlay", ""),
            ),
            (
                "cleanup_delta",
                "정리 마스크 변화량",
                debug_paths.get("cleanup_delta", ""),
            ),
            (
                "inpainted_image",
                "인페인트 결과",
                cleaned_output_path,
            ),
        ):
            self._maybe_emit_preview_image(
                index=index,
                total=total_images,
                image_path=ctx.image_path,
                stage_key=stage_key,
                stage_label=stage_label,
                export_settings=export_settings,
                preferred_path=preferred_path,
            )
        processing_action_skipped = (
            str(ctx.inpaint_diagnostics.get("status", "") or "")
            == "processing_action_skipped"
        )
        stage_kwargs: dict[str, Any] = {
            "patch_count": len(ctx.patches or []),
            "cache_status": ctx.project_inpaint_checkpoint_status,
        }
        if processing_action_skipped:
            stage_kwargs["reason"] = "no_translate_inpaint_blocks"
        self.main_page.image_ctrl.mark_processing_stage(
            ctx.image_path,
            "inpaint",
            "skipped" if processing_action_skipped else "completed",
            **stage_kwargs,
        )
        self._emit_benchmark_event(
            "inpaint_end",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            block_count=len(ctx.blk_list or []),
            patch_count=len(ctx.patches or []),
            project_checkpoint_status=ctx.project_inpaint_checkpoint_status,
            skip_reason=(
                "no_translate_inpaint_blocks"
                if processing_action_skipped
                else ""
            ),
            inpaint_runtime_diagnostics=dict(
                ctx.inpaint_diagnostics or {}
            ),
        )

    def _inpaint_pages(self, pages: list[StagePageContext]) -> bool:
        total_images = len(pages)
        settings_page = self._settings_page()
        export_settings = self._effective_export_settings(settings_page)
        hd_strategy_settings = settings_page.get_hd_strategy_settings()
        hd_strategy = settings_page.ui.value_mappings.get(
            hd_strategy_settings.get("strategy", ""),
            hd_strategy_settings.get("strategy", ""),
        )
        runtime = get_inpainter_runtime(settings_page)
        model_identity = registered_inpainter_model_identity(
            str(runtime.get("key", "") or ""),
            str(runtime.get("backend", "") or ""),
        )
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if snapshot is not None:
            snapshot.record_runtime_identity("inpaint", model_identity)
        mask_settings = settings_page.get_mask_refiner_settings()
        config = get_config(settings_page)
        checkpoint_store = getattr(self, "_project_checkpoint_store", None)
        runtime_loaded = False

        def _iter_prepared_pages():
            for index, ctx in enumerate(pages):
                inpaint_blocks = protected_blocks = page_state = brush_strokes = None
                project_hit = zero_mask = automatic_mask = merged_mask = None
                self._raise_if_cancelled()
                self._drain_render_futures(block=False)
                if ctx.failed_stage:
                    continue
                try:
                    self._ensure_source_image(ctx)
                except OperationCancelledError:
                    raise
                except Exception as exc:
                    reason = str(exc)
                    self._mark_page_failed(
                        ctx,
                        index=index,
                        total_images=total_images,
                        stage="inpaint",
                        reason=reason,
                        detail="" if reason in _SOURCE_IMAGE_FAILURE_REASONS else None,
                        extra={
                            **ctx.page_ocr_metrics,
                            **ctx.page_translation_metrics,
                        },
                    )
                    continue
                self._set_current_image(ctx.image_path)
                self.emit_progress(index, total_images, 3, 10, False, stage_name='inpaint-all')
                if ctx.no_text_detected:
                    ctx.inpaint_input_img = ctx.image
                    ctx.patches = []
                    ctx.project_inpaint_checkpoint_status = "skipped"
                    if (
                        checkpoint_store is not None
                        and ctx.source_decoded_sha256
                        and ctx.detection_fingerprint
                    ):
                        ctx.project_translation_fingerprint = (
                            build_skipped_stage_fingerprint(
                                stage="translation",
                                source_sha256=ctx.source_decoded_sha256,
                                detection_fingerprint=ctx.detection_fingerprint,
                                reason="no_text_detected",
                            )
                        )
                        ctx.project_translation_checkpoint_status = "skipped"
                        ctx.project_inpaint_fingerprint = (
                            build_skipped_stage_fingerprint(
                                stage="inpaint",
                                source_sha256=ctx.source_decoded_sha256,
                                detection_fingerprint=ctx.detection_fingerprint,
                                reason="no_text_detected",
                            )
                        )
                        ctx.project_inpaint_artifact_sha256 = (
                            decoded_image_sha256(ctx.image)
                        )
                    self.main_page.image_ctrl.mark_processing_stage(
                        ctx.image_path,
                        "inpaint",
                        "skipped",
                        reason="no_text_detected",
                        patch_count=0,
                    )
                    self._emit_benchmark_event(
                        "inpaint_end",
                        image_path=ctx.image_path,
                        image_index=index,
                        total_images=total_images,
                        block_count=0,
                        patch_count=0,
                        skip_reason="no_text_detected",
                        project_checkpoint_status="skipped",
                    )
                    # 인페인팅은 건너뛰어도 **출력은 반드시 나가야 한다.** 이 분기가
                    # 렌더 제출 없이 넘어가는 바람에, 텍스트가 없다고 판정된 페이지는
                    # 정상 경로로 파일을 남기지 못했다. 실측 366장에서 15장이 여기로
                    # 빠져 배치 끝 폴백이 대신 저장했고, 실패가 아닌데도 실패 경로로
                    # 처리됐다. 글자가 없으면 렌더할 텍스트가 없을 뿐, 페이지 자체는
                    # 그대로 내보내면 된다.
                    self._submit_or_inline_render(
                        ctx,
                        index=index,
                        total_images=total_images,
                        export_settings=export_settings,
                    )
                    continue
                self._emit_benchmark_event(
                    "inpaint_start",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(ctx.blk_list or []),
                )
                try:
                    inpaint_blocks, protected_blocks = (
                        split_inpaint_protected_ocr_blocks(ctx.blk_list)
                    )
                    page_state = self._ensure_page_state(ctx.image_path)
                    brush_strokes = list(
                        page_state.get("brush_strokes", []) or []
                    )

                    if not inpaint_blocks and not brush_strokes:
                        zero_mask = np.zeros(
                            ctx.image.shape[:2],
                            dtype=np.uint8,
                        )
                        ctx.inpaint_input_img = np.ascontiguousarray(
                            ctx.image.copy(),
                            dtype=np.uint8,
                        )
                        ctx.raw_mask = zero_mask.copy()
                        ctx.mask = zero_mask
                        protected_reasons = [
                            str(
                                getattr(
                                    block,
                                    "_inpaint_protected_reason",
                                    "",
                                )
                                or ""
                            )
                            for block in protected_blocks
                        ]
                        ctx.mask_details = {
                            "raw_mask": ctx.raw_mask,
                            "final_mask": ctx.mask,
                            "processing_action_skipped": True,
                            "inpaint_protected_block_count": len(
                                protected_blocks
                            ),
                            "inpaint_protected_reasons": protected_reasons,
                        }
                        ctx.cleanup_stats = {
                            "applied": False,
                            "component_count": 0,
                            "block_count": 0,
                            "reason": "no_translate_inpaint_blocks",
                        }
                        ctx.inpaint_diagnostics = {
                            "status": "processing_action_skipped",
                            "reason": "no_translate_inpaint_blocks",
                            "inference_call_count": 0,
                            "cpu_fallback_used": False,
                        }
                        ctx.project_inpaint_checkpoint_status = "skipped"
                        if (
                            checkpoint_store is not None
                            and ctx.source_decoded_sha256
                            and ctx.detection_fingerprint
                        ):
                            ctx.project_inpaint_fingerprint = (
                                build_skipped_stage_fingerprint(
                                    stage="inpaint",
                                    source_sha256=ctx.source_decoded_sha256,
                                    detection_fingerprint=(
                                        ctx.detection_fingerprint
                                    ),
                                    reason="no_translate_inpaint_blocks",
                                )
                            )
                        ctx.project_inpaint_artifact_sha256 = (
                            decoded_image_sha256(ctx.inpaint_input_img)
                        )
                        self._finish_inpaint_page(
                            ctx,
                            index=index,
                            total_images=total_images,
                            runtime=runtime,
                            hd_strategy=hd_strategy,
                            export_settings=export_settings,
                        )
                        self._submit_or_inline_render(
                            ctx,
                            index=index,
                            total_images=total_images,
                            export_settings=export_settings,
                        )
                        continue

                    project_hit = None
                    if (
                        checkpoint_store is not None
                        and ctx.project_checkpoint_page_key
                        and ctx.source_decoded_sha256
                        and ctx.detection_fingerprint
                        and ctx.project_ocr_fingerprint
                    ):
                        try:
                            ctx.project_inpaint_identity = self._with_run_settings_identity(
                                build_inpaint_identity(
                                    source_sha256=ctx.source_decoded_sha256,
                                    detection_fingerprint=ctx.detection_fingerprint,
                                    ocr_fingerprint=ctx.project_ocr_fingerprint,
                                    blocks=inpaint_blocks,
                                    brush_strokes=brush_strokes,
                                    runtime=runtime,
                                    model_identity=model_identity,
                                    hd_strategy=hd_strategy_settings,
                                    mask_settings=mask_settings,
                                ),
                                "inpaint",
                            )
                            ctx.project_inpaint_fingerprint = (
                                build_inpaint_fingerprint(
                                    ctx.project_inpaint_identity
                                )
                            )
                            project_hit = lookup_inpaint_checkpoint(
                                checkpoint_store,
                                page_key=ctx.project_checkpoint_page_key,
                                fingerprint=ctx.project_inpaint_fingerprint,
                                identity=ctx.project_inpaint_identity,
                                source_shape=tuple(
                                    int(item) for item in ctx.image.shape
                                ),
                                current_blocks=ctx.blk_list,
                            )
                        except Exception:
                            logger.warning(
                                "Inpaint checkpoint lookup failed open for %s.",
                                ctx.image_name,
                                exc_info=True,
                            )
                            ctx.project_inpaint_identity = {}
                            ctx.project_inpaint_fingerprint = ""
                            project_hit = None
                    if project_hit is not None:
                        restore_inpaint_block_state(
                            ctx.blk_list,
                            project_hit.block_states,
                        )
                        ctx.inpaint_input_img = project_hit.cleaned_image
                        ctx.raw_mask = project_hit.raw_mask
                        ctx.mask = project_hit.final_mask
                        ctx.mask_details = {
                            "raw_mask": ctx.raw_mask,
                            "final_mask": ctx.mask,
                            "project_checkpoint_restored": True,
                        }
                        if protected_blocks:
                            ctx.mask_details[
                                "inpaint_protected_block_count"
                            ] = len(protected_blocks)
                            ctx.mask_details[
                                "inpaint_protected_reasons"
                            ] = [
                                getattr(
                                    block,
                                    "_inpaint_protected_reason",
                                    "",
                                )
                                for block in protected_blocks
                            ]
                        ctx.cleanup_stats = project_hit.cleanup_stats
                        ctx.inpaint_diagnostics = {
                            "status": "project_checkpoint_hit",
                            "inference_call_count": 0,
                            "cpu_fallback_used": False,
                        }
                        ctx.project_inpaint_artifact_sha256 = (
                            project_hit.cleaned_decoded_sha256
                        )
                        ctx.project_inpaint_checkpoint_status = "hit"
                        self._finish_inpaint_page(
                            ctx,
                            index=index,
                            total_images=total_images,
                            runtime=runtime,
                            hd_strategy=hd_strategy,
                            export_settings=export_settings,
                        )
                        self._submit_or_inline_render(
                            ctx,
                            index=index,
                            total_images=total_images,
                            export_settings=export_settings,
                        )
                        continue

                    with self._measure_performance(
                        stage="inpaint",
                        operation="mask_generation",
                        workload={
                            "block_count": len(inpaint_blocks),
                            "page_pixel_count": int(ctx.image.shape[0])
                            * int(ctx.image.shape[1]),
                        },
                    ):
                        ctx.mask_details = generate_mask(
                            ctx.image,
                            inpaint_blocks,
                            settings=mask_settings,
                            return_details=True,
                            precomputed_mask_details=ctx.precomputed_mask_details,
                        )
                    if protected_blocks:
                        ctx.mask_details["inpaint_protected_block_count"] = len(
                            protected_blocks
                        )
                        ctx.mask_details["inpaint_protected_reasons"] = [
                            getattr(block, "_inpaint_protected_reason", "")
                            for block in protected_blocks
                        ]
                    ctx.mask = np.ascontiguousarray(
                        ctx.mask_details["final_mask"]
                    )
                    ctx.raw_mask = np.ascontiguousarray(
                        ctx.mask_details["raw_mask"]
                    )
                    if brush_strokes:
                        automatic_mask = np.ascontiguousarray(ctx.mask.copy())
                        merged_mask = (
                            self.inpainting._generate_mask_from_saved_strokes(
                                brush_strokes,
                                ctx.image,
                                base_mask=ctx.mask,
                            )
                        )
                        if merged_mask is not None:
                            ctx.mask = np.ascontiguousarray(
                                merged_mask,
                                dtype=np.uint8,
                            )
                            ctx.mask_details["final_mask"] = ctx.mask
                            (
                                ctx.mask_details["protected_corner_mask"],
                                released_protected_pixels,
                            ) = release_protected_mask_for_explicit_additions(
                                ctx.mask_details.get("protected_corner_mask"),
                                automatic_mask,
                                ctx.mask,
                                ctx.image.shape,
                            )
                            ctx.mask_details[
                                "project_brush_strokes_applied"
                            ] = True
                            ctx.mask_details[
                                "protected_corner_brush_override_pixel_count"
                            ] = int(released_protected_pixels)

                    ctx.project_inpaint_checkpoint_status = (
                        "miss" if checkpoint_store is not None else "disabled"
                    )
                    automatic_mask = merged_mask = None
                    protected_blocks = page_state = brush_strokes = None
                    yield index, ctx, inpaint_blocks
                    inpaint_blocks = None
                except _PriorRenderBookkeepingError:
                    raise
                except OperationCancelledError:
                    raise
                except Exception as exc:
                    detail = (
                        f"{type(exc).__name__}: {exc}\n\n"
                        f"{traceback.format_exc()}"
                    )
                    self._mark_page_failed(
                        ctx,
                        index=index,
                        total_images=total_images,
                        stage="inpaint",
                        reason=str(exc),
                        detail=detail,
                        extra={
                            **self._memory_exhaustion_metrics(exc),
                            **ctx.page_ocr_metrics,
                            **ctx.page_translation_metrics,
                        },
                    )

        for index, ctx, inpaint_blocks in _iter_prepared_pages():
            if ctx.failed_stage:
                continue
            self._raise_if_cancelled()
            self._drain_render_futures(block=False)
            if not runtime_loaded:
                with self._measure_performance(
                    stage="inpaint",
                    operation="model_load",
                    workload={"page_count": 1},
                    service="inpainter",
                ):
                    self._ensure_inpainter()
                self._sample_performance_resources("inpainter_model_ready")
                runtime_loaded = True
                refreshed_model_identity = registered_inpainter_model_identity(
                    str(runtime.get("key", "") or ""),
                    str(runtime.get("backend", "") or ""),
                )
                if refreshed_model_identity != model_identity:
                    model_identity = refreshed_model_identity
                    if ctx.project_inpaint_identity:
                        page_state = self._ensure_page_state(ctx.image_path)
                        brush_strokes = list(
                            page_state.get("brush_strokes", []) or []
                        )
                        ctx.project_inpaint_identity = self._with_run_settings_identity(
                            build_inpaint_identity(
                                source_sha256=ctx.source_decoded_sha256,
                                detection_fingerprint=ctx.detection_fingerprint,
                                ocr_fingerprint=ctx.project_ocr_fingerprint,
                                blocks=inpaint_blocks,
                                brush_strokes=brush_strokes,
                                runtime=runtime,
                                model_identity=model_identity,
                                hd_strategy=hd_strategy_settings,
                                mask_settings=mask_settings,
                            ),
                            "inpaint",
                        )
                        ctx.project_inpaint_fingerprint = build_inpaint_fingerprint(
                            ctx.project_inpaint_identity
                        )
                        page_state = brush_strokes = None
                self._raise_if_cancelled()
                self._drain_render_futures(block=False)
            try:
                def run_inpaint_forward():
                    source_image = (
                        ctx.image
                        if ctx.image is not None
                        else self._ensure_source_image(ctx)
                    )
                    with self._measure_performance(
                        stage="inpaint",
                        operation="model_forward",
                        workload={
                            "block_count": len(inpaint_blocks),
                            "mask_pixel_count": int(np.count_nonzero(ctx.mask)),
                        },
                        service="inpainter",
                    ):
                        return self.inpainting.inpaint_with_blocks(
                            source_image,
                            ctx.mask,
                            inpaint_blocks,
                            config=config,
                            settings_page=settings_page,
                            raw_source_mask=ctx.raw_mask,
                            positive_claim_raw_mask=ctx.mask_details.get(
                                "positive_claim_raw_mask"
                            ),
                            protected_corner_mask=ctx.mask_details.get(
                                "protected_corner_mask"
                            ),
                            protect_mask=ctx.mask_details.get("protect_mask"),
                        )

                ctx.inpaint_input_img = self._run_with_host_memory_retry(
                    ctx,
                    "inpainter forward",
                    run_inpaint_forward,
                )
                self._sample_performance_resources("inpainter_forward_end")
                ctx.inpaint_diagnostics = dict(
                    getattr(
                        self.inpainting,
                        "last_inpaint_diagnostics",
                        {},
                    )
                    or {}
                )
                ctx.inpaint_diagnostics["model_identity"] = copy.deepcopy(
                    model_identity
                )
                self._raise_if_cancelled()
                with self._measure_performance(
                    stage="inpaint",
                    operation="cleanup_and_composite",
                    workload={
                        "block_count": len(inpaint_blocks),
                        "mask_pixel_count": int(np.count_nonzero(ctx.mask)),
                    },
                ):
                    routing_evidence = tuple(
                        getattr(
                            self.inpainting,
                            "last_inpaint_evidence",
                            (),
                        )
                        or ()
                    )
                    try:
                        cleanup = run_inpaint_cleanup(
                            InpaintCleanupInput(
                                image=ctx.image,
                                inpaint_input_img=ctx.inpaint_input_img,
                                mask=ctx.mask,
                                mask_details=ctx.mask_details,
                                inpaint_blocks=inpaint_blocks,
                                config=config,
                                page_label=f"{index + 1}/{total_images}",
                                inpaint_edit_mask=getattr(
                                    self.inpainting,
                                    "last_inpaint_edit_mask",
                                    None,
                                ),
                                routing_evidence=routing_evidence,
                            )
                        )
                    finally:
                        self.inpainting.last_inpaint_evidence = ()
                    ctx.inpaint_input_img = cleanup.inpaint_input_img
                    ctx.mask = cleanup.mask
                    ctx.cleanup_stats = cleanup.cleanup_stats
                    outside_before_restore = cleanup.outside_before_restore
                    outside_after_restore = cleanup.outside_after_restore
                    # 진행 보고는 파이프라인 스레드에 남긴다. 계산과 달리 이건
                    # 시그널을 건드린다.
                    self._report_residue_cleanup(
                        index=index,
                        total=total_images,
                        image_path=ctx.image_path,
                        cleanup_stats=ctx.cleanup_stats,
                    )
                ctx.inpaint_diagnostics[
                    "outside_mask_changed_before_restore"
                ] = int(outside_before_restore)
                ctx.inpaint_diagnostics[
                    "outside_mask_changed_pixel_count"
                ] = int(outside_after_restore)
                if outside_after_restore:
                    raise RuntimeError(inpaint_outside_mask_message())
                ctx.mask_details[
                    "inpaint_runtime_diagnostics"
                ] = copy.deepcopy(ctx.inpaint_diagnostics)
                self._raise_if_cancelled()
                ctx.inpaint_input_img = np.ascontiguousarray(
                    ctx.inpaint_input_img,
                    dtype=np.uint8,
                )
                ctx.mask = np.ascontiguousarray(ctx.mask, dtype=np.uint8)
                ctx.project_inpaint_artifact_sha256 = decoded_image_sha256(
                    ctx.inpaint_input_img
                )
                if ctx.project_inpaint_identity:
                    try:
                        stored = record_inpaint_checkpoint(
                            checkpoint_store,
                            page_key=ctx.project_checkpoint_page_key,
                            fingerprint=ctx.project_inpaint_fingerprint,
                            identity=ctx.project_inpaint_identity,
                            blocks=ctx.blk_list,
                            cleaned_image=ctx.inpaint_input_img,
                            raw_mask=ctx.raw_mask,
                            final_mask=ctx.mask,
                            cleanup_stats=ctx.cleanup_stats,
                            cleaned_decoded_sha256=(
                                ctx.project_inpaint_artifact_sha256
                            ),
                        )
                    except Exception:
                        logger.warning(
                            "Inpaint checkpoint publication failed open for "
                            "%s.",
                            ctx.image_name,
                            exc_info=True,
                        )
                        stored = False
                    ctx.project_inpaint_checkpoint_status = (
                        "refreshed" if stored else "miss"
                    )
                self._finish_inpaint_page(
                    ctx,
                    index=index,
                    total_images=total_images,
                    runtime=runtime,
                    hd_strategy=hd_strategy,
                    export_settings=export_settings,
                )
                self._submit_or_inline_render(
                    ctx,
                    index=index,
                    total_images=total_images,
                    export_settings=export_settings,
                )
            except _PriorRenderBookkeepingError:
                raise
            except OperationCancelledError:
                raise
            except Exception as exc:
                detail = (
                    f"{type(exc).__name__}: {exc}\n\n"
                    f"{traceback.format_exc()}"
                )
                self._mark_page_failed(
                    ctx,
                    index=index,
                    total_images=total_images,
                    stage="inpaint",
                    reason=str(exc),
                    detail=detail,
                    extra={
                        **ctx.page_ocr_metrics,
                        **ctx.page_translation_metrics,
                    },
                )
            cleanup = routing_evidence = None
            inpaint_blocks = page_state = brush_strokes = None
        return runtime_loaded

    def _release_gemma_before_inpainter(self) -> None:
        """인페인팅 전에 Router 컨테이너를 확실히 내린다.

        번역 단계는 정상 종료 시 이미 Gemma 를 정지한다. 이 함수는 그 뒤에도 남아
        있는 경우를 위한 확실한 마감이다. 컨테이너가 열려 있으면 아무 모델이 없어도
        CUDA 컨텍스트로 약 278 MiB 를 붙들고, 그만큼 LaMa 가 못 쓴다. 예전 순서에서는
        그 상태로 인페인팅 sweep 전체(실측 467초)를 지났다.
        """

        runtime_manager = getattr(
            self.main_page, "local_translation_runtime_manager", None
        )
        if not isinstance(runtime_manager, LocalGemmaRuntimeManager):
            return
        try:
            self._shutdown_runtime_with_retry(
                "Gemma",
                runtime_manager,
                context="translation-to-inpaint handoff",
                raise_on_failure=False,
                service="gemma",
            )
        except Exception:
            # 인페인팅을 막지 않는다. 남은 컨텍스트는 VRAM 여유를 줄일 뿐이고,
            # 실제로 부족하면 인페인터 적재가 그 사실을 드러낸다.
            logger.warning(
                "Could not stop the Gemma runtime before inpainting; continuing.",
                exc_info=True,
            )

    def _release_inpainter_before_render(
        self,
        pages: list[StagePageContext],
        *,
        handoff_outcome: str = "completed",
    ) -> None:
        """인페인팅이 끝나면 LaMa 를 내린다. 다음은 렌더다.

        예전에는 여기서 Gemma 예열을 시작했다. 순서가 번역 → 인페인팅으로 바뀌면서
        이 지점 다음은 번역이 아니라 렌더가 되었고, 그 훅은 도달할 수 없게 되었다.
        두 호출부 모두 `start_gemma=False` 를 넘기고 있었으므로 매개변수째 걷어낸다.
        """
        try:
            report = self.inpainting.release_inpainter_resources()
        except BaseException:
            self._release_inpainter_runtime_lease(
                release_succeeded=False,
            )
            raise
        gate = dict(report.get("vram_release_gate") or {})
        self._inpainter_release_gate = gate
        self._emit_benchmark_event(
            "inpainter_release",
            handoff_policy="after-release",
            handoff_outcome=handoff_outcome,
            inpainter_release=report,
            inpainter_gpu_release_expected=bool(report.get("gpu_release_expected")),
            inpainter_vram_release_required=bool(gate.get("required")),
            inpainter_vram_release_observed=gate.get("observed"),
            inpainter_vram_release_status=str(gate.get("status") or ""),
            inpainter_vram_release_elapsed_sec=float(gate.get("elapsed_sec", 0.0) or 0.0),
        )
        release_observed = not bool(
            gate.get("required") and not gate.get("observed")
        )
        enforce_release = gpu_release_enforcement_enabled()
        self._release_inpainter_runtime_lease(
            release_succeeded=release_observed or not enforce_release,
        )
        if not release_observed:
            if enforce_release:
                raise RuntimeError(
                    QCoreApplication.translate(
                        "StageBatchedProcessor",
                        "Gemma could not start because inpainter VRAM release was not confirmed."
                    )
                )
            logger.warning(
                "인페인터 VRAM 반환을 확인하지 못했습니다(status=%s). 렌더 단계를 계속합니다.",
                gate.get("status", "unknown"),
            )

    def _build_project_translation_identity(
        self,
        ctx: StagePageContext,
        translator: Translator,
        *,
        extra_context: str,
        project_glossary: list[dict[str, str]],
        runtime_manager: Any,
    ) -> dict[str, Any] | None:
        checkpoint_store = getattr(self, "_project_checkpoint_store", None)
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if (
            checkpoint_store is None
            or (
                snapshot is not None
                and not snapshot.cacheable_stages.get("translate", True)
            )
            or not ctx.project_ocr_fingerprint
            or not translator.uses_persistent_translation_memory
            or not isinstance(runtime_manager, LocalGemmaRuntimeManager)
        ):
            return None
        try:
            runtime_identity = _safe_runtime_identity(
                runtime_manager.get_translation_cache_identity(self._settings_page())
            )
            if (
                not isinstance(runtime_identity, dict)
                or not runtime_identity.get("model_sha256")
                or not runtime_identity.get("runtime_fingerprint")
            ):
                return None
            engine = translator.engine
            engine_contract = {
                "contract_version": 1,
                "model": str(getattr(engine, "model", "") or ""),
                "chunk_size": int(
                    getattr(engine, "chunk_size", 0) or 0
                ),
                "request_mode": str(
                    getattr(engine, "request_mode", "") or ""
                ),
                "prompt_profile": str(
                    getattr(engine, "prompt_profile", "") or ""
                ),
                "response_format_mode": str(
                    getattr(engine, "response_format_mode", "") or ""
                ),
                "response_schema_mode": str(
                    getattr(engine, "response_schema_mode", "") or ""
                ),
                "think_briefly_prompt": bool(
                    getattr(engine, "think_briefly_prompt", False)
                ),
                "contextual_merge_input": bool(
                    getattr(engine, "contextual_merge_input", False)
                ),
                "temperature": float(
                    getattr(engine, "temperature", 0.0) or 0.0
                ),
                "top_k": int(getattr(engine, "top_k", 0) or 0),
                "top_p": float(
                    getattr(engine, "top_p", 0.0) or 0.0
                ),
                "min_p": float(
                    getattr(engine, "min_p", 0.0) or 0.0
                ),
                "max_tokens": int(
                    getattr(engine, "max_tokens", 0) or 0
                ),
            }
            store = getattr(self.main_page, "translation_memory_store", None)
            tm_revision_getter = getattr(store, "get_tm_revision", None)
            tm_revision = (
                int(tm_revision_getter())
                if callable(tm_revision_getter)
                else 0
            )
            settings_page = self._settings_page()
            engine_contract["translation_memory"] = {
                **dict(
                    settings_page.get_translation_memory_settings() or {}
                ),
                "tm_revision": tm_revision,
            }
            engine_contract["ocr_processing_contract"] = {
                "schema_version": int(
                    ctx.ocr_processing_summary.get("schema_version", 0)
                    or 0
                ),
                "selected_blocks": [
                    {
                        "block_id": str(
                            getattr(block, "block_id", "") or ""
                        ),
                        "semantic_role": str(
                            getattr(block, "semantic_role", "") or ""
                        ),
                        "processing_action": str(
                            getattr(block, "processing_action", "") or ""
                        ),
                    }
                    for block in ctx.translation_blocks
                ],
            }
            return self._with_run_settings_identity(
                build_translation_identity(
                    ocr_fingerprint=ctx.project_ocr_fingerprint,
                    source_lang=ctx.source_lang,
                    target_lang=ctx.target_lang,
                    extra_context=extra_context,
                    translator_key=translator.translator_key,
                    translator_engine=engine.__class__.__name__,
                    translator_settings=engine_contract,
                    runtime_identity=runtime_identity,
                    dictionary_fingerprint=canonical_sha256(
                        settings_page.get_translation_result_dictionary_rules()
                        or []
                    ),
                    project_glossary_sha256=(
                        project_glossary_sha256(project_glossary)
                        if project_glossary
                        else ""
                    ),
                ),
                "translate",
            )
        except Exception:
            logger.warning(
                "Translation checkpoint identity resolution failed open for "
                "%s.",
                ctx.image_name,
                exc_info=True,
            )
            return None

    @staticmethod
    def _translation_snapshot_for_blocks(
        snapshot: list[dict[str, Any]] | None,
        blocks: list[Any],
    ) -> list[dict[str, Any]]:
        by_id = {
            str(item.get("block_id", "") or ""): item
            for item in list(snapshot or [])
            if isinstance(item, dict)
            and str(item.get("block_id", "") or "")
        }
        selected: list[dict[str, Any]] = []
        for block in blocks:
            block_id = str(getattr(block, "block_id", "") or "")
            item = by_id.get(block_id)
            if item is None:
                return []
            selected.append(copy.deepcopy(item))
        return selected

    def _install_stage_gemma_runtime_guard(
        self,
        translators: dict[int, Translator],
        settings_page: Any,
        runtime_manager: Any,
    ) -> None:
        if self._stage_gemma_runtime_ensure_metrics:
            return
        create_guard = getattr(
            runtime_manager,
            "stage_run_runtime_ensure",
            None,
        )
        if not callable(create_guard):
            return
        run_ensure = create_guard(
            settings_page,
            resource_arbiter=self._runtime_resource_arbiter(),
            runtime_service="gemma",
            cancel_checker=self._prewarm_cancel_checker,
            progress_callback=self._runtime_progress_callback(),
        )
        if (
            not isinstance(run_ensure, tuple)
            or len(run_ensure) != 2
            or not callable(run_ensure[0])
            or not isinstance(run_ensure[1], dict)
        ):
            return
        callback, metrics = run_ensure
        seen_engines: set[int] = set()
        for translator in translators.values():
            engine = getattr(translator, "engine", None)
            setter = getattr(engine, "set_runtime_ensure_callback", None)
            if not callable(setter) or id(engine) in seen_engines:
                continue
            seen_engines.add(id(engine))
            self._stage_gemma_runtime_ensure_originals.append(
                (engine, getattr(engine, "_runtime_ensure_callback", None))
            )
            setter(callback)
        if seen_engines:
            self._stage_gemma_runtime_ensure_metrics = metrics

    def _restore_stage_gemma_runtime_ensure_callbacks(self) -> None:
        originals = list(
            getattr(self, "_stage_gemma_runtime_ensure_originals", []) or []
        )
        self._stage_gemma_runtime_ensure_originals = []
        for engine, callback in reversed(originals):
            setter = getattr(engine, "set_runtime_ensure_callback", None)
            if not callable(setter):
                continue
            try:
                setter(callback)
            except Exception:
                logger.warning(
                    "Could not restore the Gemma runtime ensure callback.",
                    exc_info=True,
                )

    def _translate_all(self, pages: list[StagePageContext]) -> None:
        total_images = len(pages)
        settings_page = self._settings_page()
        extra_context = settings_page.get_llm_settings()["extra_context"]
        snapshot = getattr(self, "_run_settings_snapshot", None)
        raw_project_glossary = copy.deepcopy(
            snapshot.project_glossary
            if snapshot is not None
            else list(getattr(self.main_page, "project_glossary", []) or [])
        )
        translator_key = settings_page.get_tool_selection("translator")
        runtime_manager = getattr(
            self.main_page,
            "local_translation_runtime_manager",
            None,
        )

        prepared_translators: dict[int, Translator] = {}
        project_hits: dict[int, Any] = {}
        gemma_runtime_required = False
        planning_started_at = time.perf_counter()
        for ctx in pages:
            self._record_source_unit_roster(ctx)
            self._record_source_output_relations(
                ctx,
                ctx.blk_list,
                output_observed=False,
            )
            if ctx.failed_stage or ctx.no_text_detected:
                continue
            ctx.translation_blocks = select_translate_inpaint_blocks(
                ctx.blk_list
            )
            for block in ctx.blk_list:
                block_id = ensure_text_block_id(block)
                action = str(
                    getattr(block, "processing_action", "") or ""
                )
                if action == PROCESSING_ACTION_PRESERVE:
                    self._set_source_unit_status(
                        ctx,
                        block_id,
                        "preserved",
                        str(
                            getattr(block, "processing_decision_source", "")
                            or "processing_action_preserve"
                        ),
                    )
                elif action == PROCESSING_ACTION_REVIEW:
                    self._set_source_unit_status(
                        ctx,
                        block_id,
                        "unjudged",
                        "review_required",
                    )
            if not ctx.translation_blocks:
                ctx.project_translation_checkpoint_status = "skipped"
                ctx.project_translation_fingerprint = (
                    build_skipped_stage_fingerprint(
                        stage="translation",
                        source_sha256=ctx.source_decoded_sha256,
                        detection_fingerprint=ctx.detection_fingerprint,
                        reason="no_translate_inpaint_blocks",
                    )
                )
                continue
            translator = Translator(
                self.main_page,
                ctx.source_lang,
                ctx.target_lang,
                project_glossary=raw_project_glossary,
                settings_page=settings_page,
                language_mapping=(
                    snapshot.language_mapping if snapshot is not None else None
                ),
                factory_cache_scope=(
                    getattr(self, "_stage_factory_cache_scope", None)
                    if snapshot is not None
                    else None
                ),
                runtime_identity_observer=(
                    lambda identity: snapshot.record_runtime_identity(
                        "translate", identity
                    )
                    if snapshot is not None
                    else None
                ),
            )
            prepared_translators[id(ctx)] = translator
            identity = self._build_project_translation_identity(
                ctx,
                translator,
                extra_context=extra_context,
                project_glossary=raw_project_glossary,
                runtime_manager=runtime_manager,
            )
            if identity is not None:
                try:
                    ctx.project_translation_identity = identity
                    ctx.project_translation_fingerprint = (
                        build_translation_fingerprint(identity)
                    )
                    project_hit = lookup_translation_checkpoint(
                        getattr(self, "_project_checkpoint_store", None),
                        page_key=ctx.project_checkpoint_page_key,
                        fingerprint=ctx.project_translation_fingerprint,
                        identity=identity,
                        current_blocks=ctx.translation_blocks,
                        project_snapshot=(
                            self._translation_snapshot_for_blocks(
                                ctx.project_translation_snapshot,
                                ctx.translation_blocks,
                            )
                        ),
                    )
                except Exception:
                    logger.warning(
                        "Translation checkpoint lookup failed open for %s.",
                        ctx.image_name,
                        exc_info=True,
                    )
                    ctx.project_translation_identity = {}
                    ctx.project_translation_fingerprint = ""
                    project_hit = None
                if project_hit is not None:
                    apply_translation_checkpoint(
                        ctx.translation_blocks,
                        project_hit,
                    )
                    ctx.project_translation_checkpoint_status = "hit"
                    project_hits[id(ctx)] = project_hit
                    continue
                ctx.project_translation_checkpoint_status = "miss"
            if translator.uses_persistent_translation_memory:
                gemma_runtime_required = (
                    translator.prepare_translation(
                        ctx.translation_blocks,
                        extra_context,
                        project_glossary=raw_project_glossary,
                    )
                    or gemma_runtime_required
                )

        self._record_performance_detail(
            stage="translate",
            operation="plan",
            elapsed_ms=(time.perf_counter() - planning_started_at) * 1000.0,
            workload={
                "page_count": total_images,
                "translator_count": len(prepared_translators),
                "project_hit_count": len(project_hits),
            },
        )

        gemma_runtime_started = False
        if gemma_runtime_required:
            gate = dict(getattr(self, "_inpainter_release_gate", {}) or {})
            if gate.get("required") and not gate.get("observed"):
                if gpu_release_enforcement_enabled():
                    raise RuntimeError(
                        QCoreApplication.translate(
                            "StageBatchedProcessor",
                            "Gemma could not start because inpainter VRAM release was not confirmed."
                        )
                    )
                # 인페인터 VRAM 확인에 실패했다고 번역 단계를 포기하지 않는다.
                # 실제로 메모리가 부족하면 Gemma 적재가 그 사실을 드러낸다.
                logger.warning(
                    "인페인터 VRAM 반환을 확인하지 못했습니다(status=%s). "
                    "Gemma 기동을 계속합니다.",
                    gate.get("status", "unknown"),
                )
            # 프리페치가 아직 돌고 있으면 끝내고 적재한다. 같은 파일을 둘이 동시에
            # 읽으면 디스크를 두 배로 두드린다.
            self._await_gemma_page_cache_prefetch()
            self._start_gemma_prewarm()
            self._await_gemma_runtime()
            gemma_runtime_started = True
            self._install_stage_gemma_runtime_guard(
                prepared_translators,
                settings_page,
                runtime_manager,
            )

        for index, ctx in enumerate(pages):
            self._raise_if_cancelled()
            if ctx.failed_stage:
                continue
            self._set_current_image(ctx.image_path)
            self.emit_progress(index, total_images, 7, 10, False, stage_name='translate-all')
            if ctx.no_text_detected:
                self.main_page.image_ctrl.mark_processing_stage(
                    ctx.image_path,
                    "translation",
                    "skipped",
                    reason="no_text_detected",
                )
                self._emit_benchmark_event(
                    "translate_end",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=0,
                    translator_key=translator_key,
                    skip_reason="no_text_detected",
                )
                continue
            if not ctx.translation_blocks:
                self.main_page.image_ctrl.mark_processing_stage(
                    ctx.image_path,
                    "translation",
                    "skipped",
                    reason="no_translate_inpaint_blocks",
                )
                self._emit_benchmark_event(
                    "translate_end",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=0,
                    preserved_or_review_block_count=len(
                        ctx.blk_list or []
                    ),
                    translator_key=translator_key,
                    skip_reason="no_translate_inpaint_blocks",
                    project_checkpoint_status="skipped",
                )
                continue
            self._report_runtime_progress(
                phase="pipeline",
                service="gemma",
                status="running",
                step_key="translation",
                stage_name="translation",
                message=f"{index + 1}/{total_images} 페이지 Gemma 번역 중...",
                page_index=index,
                page_total=total_images,
                image_name=ctx.image_name,
            )
            self._emit_benchmark_event(
                "translate_start",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(ctx.translation_blocks),
                preserved_or_review_block_count=(
                    len(ctx.blk_list or []) - len(ctx.translation_blocks)
                ),
                translator_key=translator_key,
            )
            translator = prepared_translators[id(ctx)]
            if id(ctx) in project_hits:
                try:
                    self._persist_translation_state(
                        ctx.image_path,
                        ctx.blk_list,
                        translator_key,
                        translator.engine.__class__.__name__,
                        "project-checkpoint",
                    )
                    self._emit_benchmark_event(
                        "translate_end",
                        image_path=ctx.image_path,
                        image_index=index,
                        total_images=total_images,
                        block_count=len(ctx.translation_blocks),
                        preserved_or_review_block_count=(
                            len(ctx.blk_list or [])
                            - len(ctx.translation_blocks)
                        ),
                        translator_key=translator_key,
                        translator_engine=translator.engine.__class__.__name__,
                        cache_status="project-checkpoint",
                        project_checkpoint_status="hit",
                    )
                    raw_text_obj = json.loads(
                        get_raw_text(ctx.translation_blocks)
                    )
                    translated_text_obj = json.loads(
                        get_raw_translation(ctx.translation_blocks)
                    )
                    if not raw_text_obj or not translated_text_obj:
                        raise RuntimeError(
                            "Translation checkpoint returned empty JSON."
                        )
                    self._record_source_unit_translation_results(
                        ctx,
                        ctx.translation_blocks,
                        ctx.translation_blocks,
                    )
                    continue
                except Exception as exc:
                    self._mark_page_failed(
                        ctx,
                        index=index,
                        total_images=total_images,
                        stage="translation",
                        reason=str(exc),
                        extra={
                            **ctx.page_ocr_metrics,
                            **ctx.page_translation_metrics,
                        },
                    )
                    continue
            if translator.uses_persistent_translation_memory:
                # The factory may share one engine across page translators, and
                # the SQLite/runtime identity can change after folder preflight.
                # Refresh this page's plan immediately before use.
                with self._measure_performance(
                    stage="translate",
                    operation="refresh_plan",
                    workload={
                        "block_count": len(ctx.translation_blocks),
                    },
                ):
                    runtime_required_now = translator.prepare_translation(
                        ctx.translation_blocks,
                        extra_context,
                        project_glossary=raw_project_glossary,
                    )
                if runtime_required_now and not gemma_runtime_started:
                    gate = dict(getattr(self, "_inpainter_release_gate", {}) or {})
                    if gate.get("required") and not gate.get("observed"):
                        if gpu_release_enforcement_enabled():
                            raise RuntimeError(
                                QCoreApplication.translate(
                                    "StageBatchedProcessor",
                                    "Gemma could not start because inpainter VRAM release was not confirmed."
                                )
                            )
                        logger.warning(
                            "인페인터 VRAM 반환을 확인하지 못했습니다(status=%s). "
                            "Gemma 기동을 계속합니다.",
                            gate.get("status", "unknown"),
                        )
                    self._start_gemma_prewarm()
                    self._await_gemma_runtime()
                    gemma_runtime_started = True
                    self._install_stage_gemma_runtime_guard(
                        prepared_translators,
                        settings_page,
                        runtime_manager,
                    )
            text_only_gemma = (
                isinstance(runtime_manager, LocalGemmaRuntimeManager)
                and translator.uses_persistent_translation_memory
                and getattr(translator.engine, "img_as_llm_input", None) is False
            )
            if text_only_gemma:
                self._gemma_text_only_image_skip_count = int(
                    getattr(self, "_gemma_text_only_image_skip_count", 0)
                ) + 1

            def translate_page():
                source_image = (
                    None
                    if text_only_gemma
                    else self._ensure_source_image(ctx)
                )
                try:
                    with self._measure_performance(
                        stage="translate",
                        operation="inference_and_cache",
                        workload={
                            "block_count": len(ctx.translation_blocks),
                        },
                    ):
                        return translator.translate_with_cache_manager(
                            ctx.translation_blocks,
                            source_image,
                            extra_context,
                            self.cache_manager,
                            project_glossary=raw_project_glossary,
                        )
                finally:
                    if source_image is not None:
                        self._release_source_image(ctx)

            try:
                translated_blocks, translation_cache_status = (
                    self._run_with_host_memory_retry(
                        ctx,
                        "translation forward",
                        translate_page,
                    )
                )
                self._sample_performance_resources("gemma_request_end")
                self._raise_if_cancelled()
                with self._measure_performance(
                    stage="translate",
                    operation="dictionary_and_sanitizer",
                    workload={
                        "block_count": len(ctx.translation_blocks),
                    },
                ):
                    apply_translation_result_dictionary(
                        ctx.translation_blocks,
                        settings_page.get_translation_result_dictionary_rules(),
                    )
                ctx.page_translation_metrics = self._translation_benchmark_metrics(translator)
                self._persist_translation_state(
                    ctx.image_path,
                    ctx.blk_list,
                    translator_key,
                    translator.engine.__class__.__name__,
                    translation_cache_status,
                )
                if ctx.project_translation_identity:
                    try:
                        stored = record_translation_checkpoint(
                            getattr(
                                self,
                                "_project_checkpoint_store",
                                None,
                            ),
                            page_key=ctx.project_checkpoint_page_key,
                            fingerprint=(
                                ctx.project_translation_fingerprint
                            ),
                            identity=ctx.project_translation_identity,
                            blocks=ctx.translation_blocks,
                        )
                    except Exception:
                        logger.warning(
                            "Translation checkpoint publication failed open "
                            "for %s.",
                            ctx.image_name,
                            exc_info=True,
                        )
                        stored = False
                    ctx.project_translation_checkpoint_status = (
                        "refreshed" if stored else "miss"
                    )
                self._emit_benchmark_event(
                    "translate_end",
                    image_path=ctx.image_path,
                    image_index=index,
                    total_images=total_images,
                    block_count=len(ctx.translation_blocks),
                    preserved_or_review_block_count=(
                        len(ctx.blk_list or [])
                        - len(ctx.translation_blocks)
                    ),
                    translator_key=translator_key,
                    translator_engine=translator.engine.__class__.__name__,
                    cache_status=translation_cache_status,
                    project_checkpoint_status=(
                        ctx.project_translation_checkpoint_status
                    ),
                    **ctx.page_translation_metrics,
                )
                raw_text_obj = json.loads(
                    get_raw_text(ctx.translation_blocks)
                )
                translated_text_obj = json.loads(
                    get_raw_translation(ctx.translation_blocks)
                )
                if (not raw_text_obj) or (not translated_text_obj):
                    raise RuntimeError("Translator returned empty JSON.")
                self._record_source_unit_translation_results(
                    ctx,
                    ctx.translation_blocks,
                    translated_blocks,
                )
                self._raise_if_cancelled()
            except OperationCancelledError:
                raise
            except Exception as exc:
                failure_kind = str(
                    getattr(exc, "block_failure_kind", "") or ""
                )
                failed_block_ids = {
                    str(block_id)
                    for block_id in list(getattr(exc, "block_ids", []) or [])
                    if str(block_id)
                }
                for block in ctx.translation_blocks:
                    block_id = ensure_text_block_id(block)
                    if block_id in failed_block_ids:
                        self._set_source_unit_status(
                            ctx,
                            block_id,
                            "failed",
                            failure_kind or "translation_failed",
                        )
                    else:
                        self._set_source_unit_status(
                            ctx,
                            block_id,
                            "unjudged",
                            "translation_failure_without_unit_attribution",
                        )
                self._mark_page_failed(
                    ctx,
                    index=index,
                    total_images=total_images,
                    stage="translation",
                    reason=str(exc),
                    detail=(
                        ""
                        if str(exc) in _SOURCE_IMAGE_FAILURE_REASONS
                        else None
                    ),
                    extra={
                        **self._memory_exhaustion_metrics(exc),
                        **ctx.page_ocr_metrics,
                        **ctx.page_translation_metrics,
                    },
                )

        if (
            gemma_runtime_started
            and isinstance(runtime_manager, LocalGemmaRuntimeManager)
        ):
            self._shutdown_runtime_with_retry(
                "Gemma",
                runtime_manager,
                context="translation-to-inpaint handoff",
                raise_on_failure=True,
                service="gemma",
            )
        self._raise_if_cancelled()

    @staticmethod
    def _render_settings_checkpoint_mapping(render_settings: Any) -> dict[str, Any]:
        values = dict(vars(render_settings))
        direction = values.get("direction")
        values["direction"] = int(
            getattr(direction, "value", direction or 0)
        )
        return values

    def _prepare_render_checkpoint(
        self,
        ctx: StagePageContext,
        *,
        render_settings: Any,
        export_settings: dict[str, Any],
        target_language_code: str,
    ) -> tuple[Any | None, str]:
        checkpoint_store = getattr(self, "_project_checkpoint_store", None)
        if (
            checkpoint_store is None
            or not ctx.project_translation_fingerprint
            or not ctx.project_inpaint_fingerprint
            or not ctx.project_inpaint_artifact_sha256
        ):
            ctx.project_render_checkpoint_status = "disabled"
            return None, ""
        try:
            anchor = (
                self.main_page.image_files[0]
                if self.main_page.image_files
                else ctx.image_path
            )
            output_base_root = (
                self.main_page.get_automatic_output_series_dir(
                    ctx.directory,
                    anchor_path=anchor,
                )
            )
            snapshot = getattr(self, "_run_settings_snapshot", None)
            font_identity = (
                resolve_font_identity(
                    self.main_page,
                    str(render_settings.font_family or ""),
                )
            )
            if snapshot is not None:
                snapshot.record_runtime_identity("render", font_identity)
            ctx.project_render_identity = self._with_run_settings_identity(
                build_render_identity(
                    source_sha256=ctx.source_decoded_sha256,
                    translation_fingerprint=(
                        ctx.project_translation_fingerprint
                    ),
                    inpaint_fingerprint=ctx.project_inpaint_fingerprint,
                    inpaint_artifact_sha256=(
                        ctx.project_inpaint_artifact_sha256
                    ),
                    blocks=ctx.blk_list,
                    render_settings=self._render_settings_checkpoint_mapping(
                        render_settings
                    ),
                    export_settings=export_settings,
                    font_identity=font_identity,
                    target_language_code=target_language_code,
                    output_base_root=output_base_root,
                ),
                "render",
            )
            ctx.project_render_fingerprint = build_render_fingerprint(
                ctx.project_render_identity
            )
            hit = lookup_render_checkpoint(
                checkpoint_store,
                page_key=ctx.project_checkpoint_page_key,
                fingerprint=ctx.project_render_fingerprint,
                identity=ctx.project_render_identity,
                project_blocks=ctx.project_render_blocks,
                project_viewer_state=ctx.project_viewer_state,
                current_output_base_root=output_base_root,
            )
            ctx.project_render_checkpoint_status = (
                "hit" if hit is not None else "miss"
            )
            return hit, output_base_root
        except Exception:
            logger.warning(
                "Render checkpoint lookup failed open for %s.",
                ctx.image_name,
                exc_info=True,
            )
            ctx.project_render_checkpoint_status = "miss"
            return None, ""

    def _restore_render_project_state(
        self,
        ctx: StagePageContext,
    ) -> None:
        ctx.blk_list = [
            block.deep_copy() for block in ctx.project_render_blocks
        ]
        page_state = self._ensure_page_state(ctx.image_path)
        viewer_state = page_state.setdefault("viewer_state", {})
        viewer_state["text_items_state"] = copy.deepcopy(
            ctx.project_viewer_state.get("text_items_state", [])
        )
        viewer_state["push_to_stack"] = True
        page_state["blk_list"] = ctx.blk_list
        self.main_page.image_ctrl.mark_processing_stage(
            ctx.image_path,
            "render",
            "completed",
            cache_status="project-checkpoint",
            text_item_count=len(viewer_state["text_items_state"]),
        )
        self.main_page.image_ctrl.mark_processing_stage(
            ctx.image_path,
            "pipeline",
            "completed",
        )
        self.main_page.render_state_ready.emit(ctx.image_path)

    def _lazy_render_context(self, ctx: StagePageContext) -> tuple[Any, str]:
        """렌더에 필요한 값들을 배치당 1회만 계산한다.

        `_inpaint_pages`가 페이지마다 즉시 렌더를 제출하므로, 이 계산은
        `main_page.render_settings()`를 실제로 요구하는 첫 페이지에서만
        일어난다 — 렌더까지 가지 않는 호출부(단위 테스트의 최소 더블 포함)는
        이 표면을 갖출 필요가 없다. 폰트 캐시 워밍도 여기, 첫 렌더 제출보다
        먼저 파이프라인 스레드에서 1회 끝낸다."""
        cached = getattr(self, "_render_context_cache", None)
        if cached is not None:
            return cached
        snapshot = getattr(self, "_run_settings_snapshot", None)
        if snapshot is None:
            render_settings = self.main_page.render_settings()
            target_lang_en = self.main_page.lang_mapping.get(ctx.target_lang, ctx.target_lang)
        else:
            target_lang_en = snapshot.language_mapping.get(ctx.target_lang, ctx.target_lang)
            render_settings = replace(
                copy.deepcopy(snapshot.render_settings),
                direction=get_layout_direction(target_lang_en),
            )
        trg_lng_cd = get_language_code(target_lang_en)
        self._warm_render_font_caches(render_settings)
        cached = (render_settings, trg_lng_cd)
        self._render_context_cache = cached
        return cached

    def _wait_for_render_capacity(self, incoming_buffer_bytes: int) -> None:
        """미완료 렌더 입력 배열 추정치를 워커 수와 RAM 예산으로 제한한다."""
        max_pending = max(2, self._render_worker_count())
        pending_by_future: dict[Future, _PendingRenderJob] = {}
        while self._pending_render_jobs:
            self._raise_if_cancelled()
            try:
                buffer_budget = int(psutil.virtual_memory().available) // 2
            except Exception:
                buffer_budget = 0
            pending_bytes = sum(job.buffer_bytes for job in self._pending_render_jobs)
            if (
                len(self._pending_render_jobs) < max_pending
                and pending_bytes + incoming_buffer_bytes <= buffer_budget
                and not getattr(self, "_pending_render_memory_retries", [])
            ):
                return

            pending_by_future = {
                job.future: job for job in self._pending_render_jobs
            }
            done, _ = wait(
                set(pending_by_future),
                timeout=0.2,
                return_when=FIRST_COMPLETED,
            )
            self._raise_if_cancelled()
            for future in done:
                pending = pending_by_future[future]
                self._pending_render_jobs.remove(pending)
                try:
                    self._resolve_render_future(pending)
                except OperationCancelledError:
                    raise
                except Exception as exc:
                    raise _PriorRenderBookkeepingError(exc) from exc
        pending_by_future.clear()
        self._retry_queued_render_jobs()

    def _submit_or_inline_render(
        self,
        ctx: StagePageContext,
        *,
        index: int,
        total_images: int,
        export_settings: dict[str, Any],
    ) -> None:
        """페이지 하나의 인페인팅이 막 끝났다. 렌더 체크포인트가 있으면 그
        자리에서(저렴하므로) 처리하고, 없으면 전용 단일 워커에 넘긴 뒤 곧바로
        반환한다 — 파이프라인 스레드는 다음 페이지 인페인팅으로 계속 간다."""
        if ctx.failed_stage:
            return
        self._raise_if_cancelled()
        render_settings, trg_lng_cd = self._lazy_render_context(ctx)
        self._set_current_image(ctx.image_path)
        self._write_json_exports(
            ctx.directory,
            ctx.export_token,
            ctx.archive_bname,
            ctx.image_path,
            ctx.image,
            ctx.blk_list,
            self._ensure_page_state(ctx.image_path),
            ctx.source_lang,
            export_settings,
        )
        self._emit_benchmark_event(
            "render_start",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            block_count=len(ctx.blk_list or []),
        )
        try:
            render_hit, _output_base_root = self._prepare_render_checkpoint(
                ctx,
                render_settings=render_settings,
                export_settings=export_settings,
                target_language_code=trg_lng_cd,
            )
            if render_hit is not None:
                try:
                    final_output_path = materialize_render_checkpoint_output(
                        render_hit, check_cancelled=self._raise_if_cancelled
                    )
                except (OSError, ValueError):
                    logger.warning(
                        "Render checkpoint output materialization failed "
                        "open for %s; the page will be rendered normally.",
                        ctx.image_name,
                        exc_info=True,
                    )
                    ctx.project_render_checkpoint_status = "miss"
                    render_hit = None
                if render_hit is not None:
                    self._raise_if_cancelled()
                    self._restore_render_project_state(ctx)
                    self._finish_render_checkpoint_hit(
                        ctx,
                        index=index,
                        total_images=total_images,
                        final_output_path=final_output_path,
                        final_output_root=render_hit.output_root,
                        output_materialized=not render_hit.output_exists,
                    )
                    return

        except OperationCancelledError:
            raise
        except Exception as exc:
            self._mark_page_failed(
                ctx,
                index=index,
                total_images=total_images,
                stage="render",
                reason=str(exc),
                extra={
                    **self._memory_exhaustion_metrics(exc),
                    **ctx.page_ocr_metrics,
                    **ctx.page_translation_metrics,
                },
            )
            return

        render_buffer_bytes = _approximate_buffer_bytes(
            (ctx.image, ctx.inpaint_input_img, ctx.mask, ctx.patches)
        )
        self._wait_for_render_capacity(render_buffer_bytes)
        try:
            strict_render_symbols = should_use_strict_render_symbols(trg_lng_cd)
            output_path, output_root, output_format = self._reserve_render_output_path(
                ctx,
                export_settings=export_settings,
                page_index=index,
                total_pages=total_images,
            )
            page_state = self._ensure_page_state(ctx.image_path)
            file_on_display = (
                0 <= self.main_page.curr_img_idx < len(self.main_page.image_files)
                and self.main_page.image_files[self.main_page.curr_img_idx] == ctx.image_path
            )
            alignment = self.main_page.button_to_alignment.get(
                1,
                self.main_page.button_to_alignment[render_settings.alignment_id],
            )
            vertical_alignment = self.main_page.button_to_vertical_alignment.get(
                1,
                VERTICAL_ALIGNMENT_CENTER,
            )
            # 렌더 워커는 제출 시점의 소유 워커와 실행별 이벤트만 확인한다.
            owner = getattr(self.main_page, "current_worker", None)
            render_cancel_event = self._render_cancel_event
            job = RenderJobInput(
                image_path=ctx.image_path,
                image=ctx.image,
                inpaint_input_img=ctx.inpaint_input_img,
                mask=ctx.mask,
                patches=ctx.patches,
                blk_list=ctx.blk_list,
                translation_blocks=ctx.translation_blocks,
                no_text_detected=ctx.no_text_detected,
                trg_lng_cd=trg_lng_cd,
                render_settings=render_settings,
                strict_render_symbols=strict_render_symbols,
                alignment=alignment,
                vertical_alignment=vertical_alignment,
                viewer_state=dict(page_state.get("viewer_state", {})),
                output_path=output_path,
                output_format=output_format,
                is_cancelled=lambda: (
                    render_cancel_event.is_set()
                    or bool(getattr(owner, "is_cancelled", False))
                ),
                submitted_monotonic=time.monotonic(),
            )
            self._raise_if_cancelled()
            future = self._ensure_render_executor().submit(run_render_job, job)
            self._pending_render_jobs.append(
                _PendingRenderJob(
                    future=future,
                    ctx=ctx,
                    buffer_bytes=render_buffer_bytes,
                    index=index,
                    total_images=total_images,
                    file_on_display=file_on_display,
                    output_root=output_root,
                    started_monotonic=time.monotonic(),
                    render_job=job,
                )
            )
        except OperationCancelledError:
            raise
        except Exception as exc:
            self._mark_page_failed(
                ctx,
                index=index,
                total_images=total_images,
                stage="render",
                reason=str(exc),
                extra={**ctx.page_ocr_metrics, **ctx.page_translation_metrics},
            )

    def _finish_render_checkpoint_hit(
        self,
        ctx: StagePageContext,
        *,
        index: int,
        total_images: int,
        final_output_path: str,
        final_output_root: str,
        output_materialized: bool,
    ) -> None:
        ctx.output_path = final_output_path
        self.main_page.image_ctrl.update_processing_summary(
            ctx.image_path,
            {
                "translated_image_path": final_output_path,
                "translated_page_image_path": final_output_path,
                "export_root": final_output_root,
                "render_project_checkpoint_status": "hit",
                "render_output_materialized": output_materialized,
            },
        )
        self._emit_benchmark_event(
            "render_end",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            block_count=len(ctx.blk_list or []),
            translated_image_path=final_output_path,
            project_checkpoint_status="hit",
            render_skipped=True,
            output_materialized=output_materialized,
        )
        self._emit_benchmark_event(
            "page_done",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            block_count=len(ctx.blk_list or []),
            patch_count=len(ctx.patches or []),
            project_checkpoint_status="hit",
        )
        self._log_page_done(index, total_images, ctx.image_path, preview_path=final_output_path)
        self.emit_progress(index, total_images, 9, 10, False, stage_name='render-all')
        self._raise_if_cancelled()
        self._release_page_buffers(ctx)

    def _finish_render_page_bookkeeping(
        self,
        pending: _PendingRenderJob,
        *,
        result: RenderJobResult | None,
        exc: BaseException | None,
    ) -> None:
        """렌더 워커가 끝낸 작업 하나의 비순수 후처리를 파이프라인 스레드에서
        수행한다 — 구 `_render_all`이 하던 시그널 발신·page_state 기록·체크포인트
        기록이 전부 여기 모인다."""
        ctx = pending.ctx
        index = pending.index
        total_images = pending.total_images
        if exc is not None:
            self._mark_page_failed(
                ctx,
                index=index,
                total_images=total_images,
                stage="render",
                reason=str(exc),
                extra={**ctx.page_ocr_metrics, **ctx.page_translation_metrics},
            )
            return

        assert result is not None
        page_state = self._ensure_page_state(ctx.image_path)
        page_state.setdefault("viewer_state", {}).update(result.viewer_state)
        page_state["blk_list"] = ctx.blk_list
        if pending.file_on_display:
            for translation, font_size, blk in result.blk_rendered_events:
                self.main_page.blk_rendered.emit(translation, font_size, blk, ctx.image_path)
        self.main_page.image_ctrl.mark_processing_stage(
            ctx.image_path,
            "render",
            "completed",
            text_item_count=len(result.viewer_state.get("text_items_state", [])),
        )
        self.main_page.image_ctrl.mark_processing_stage(ctx.image_path, "pipeline", "completed")
        self.main_page.render_state_ready.emit(ctx.image_path)

        ctx.inpaint_input_img = result.inpaint_input_img
        ctx.mask = result.mask
        ctx.patches = result.patches
        if result.restore_applied:
            ctx.cleanup_stats = dict(ctx.cleanup_stats or {})
            ctx.cleanup_stats["render_restore"] = result.restore_stats
            self.main_page.patches_processed.emit(ctx.patches, ctx.image_path)
            self.main_page.image_ctrl.update_processing_summary(
                ctx.image_path,
                {
                    "render_restore_block_count": int(result.restore_stats.get("block_count", 0) or 0),
                    "render_restore_pixel_count": int(result.restore_stats.get("pixel_count", 0) or 0),
                },
            )

        # 렌더는 전용 워커에서 돈다. 파이프라인 스레드는 제출만 하고 떠나므로,
        # 워커가 돌려준 실측값을 여기서 텔레메트리에 넣지 않으면 렌더 비용이
        # 어디에도 남지 않는다. 실제로 그래서 렌더가 페이지당 2.31초를 쓰는데도
        # 리포트에서는 보이지 않았다.
        self._record_performance_detail(
            stage="render",
            operation="worker",
            elapsed_ms=float(result.worker_seconds) * 1000.0,
        )
        self._record_performance_detail(
            stage="render",
            operation="queue_wait",
            elapsed_ms=float(result.queue_wait_seconds) * 1000.0,
        )
        final_output_path = result.final_output_path
        final_output_root = pending.output_root
        ctx.output_path = final_output_path
        if ctx.project_render_identity:
            try:
                stored = record_render_checkpoint(
                    getattr(self, "_project_checkpoint_store", None),
                    page_key=ctx.project_checkpoint_page_key,
                    fingerprint=ctx.project_render_fingerprint,
                    identity=ctx.project_render_identity,
                    blocks=ctx.blk_list,
                    viewer_state=page_state.get("viewer_state", {}),
                    output_path=final_output_path,
                    output_root=final_output_root,
                )
            except Exception:
                logger.warning(
                    "Render checkpoint publication failed open for %s.",
                    ctx.image_name,
                    exc_info=True,
                )
                stored = False
            ctx.project_render_checkpoint_status = "refreshed" if stored else "miss"

        self.main_page.image_ctrl.update_processing_summary(
            ctx.image_path,
            {
                "translated_image_path": final_output_path,
                "translated_page_image_path": final_output_path,
                "export_root": final_output_root,
                "render_project_checkpoint_status": ctx.project_render_checkpoint_status,
                **({"skip_reason": "no_text_detected"} if ctx.no_text_detected else {}),
            },
        )
        self._emit_benchmark_event(
            "render_end",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            block_count=len(ctx.blk_list or []),
            translated_image_path=final_output_path,
            project_checkpoint_status=ctx.project_render_checkpoint_status,
        )
        self._emit_benchmark_event(
            "page_done",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            block_count=len(ctx.blk_list or []),
            patch_count=len(ctx.patches or []),
            **({"skip_reason": "no_text_detected"} if ctx.no_text_detected else {}),
        )
        self._log_page_done(index, total_images, ctx.image_path, preview_path=final_output_path)
        self.emit_progress(index, total_images, 9, 10, False, stage_name='render-all')
        self._release_page_buffers(ctx)

    def _release_page_buffers(self, ctx: StagePageContext) -> None:
        """끝난 페이지의 전체 해상도 배열을 놓아주고 그 사실을 기록한다."""

        released = ctx.release_page_buffers()
        if released <= 0:
            return
        self._released_page_buffer_bytes += released
        logger.debug(
            "Released %.1f MiB of page buffers for %s (run total %.1f MiB).",
            released / (1024 * 1024),
            ctx.image_name,
            self._released_page_buffer_bytes / (1024 * 1024),
        )

    def _release_source_image(self, ctx: StagePageContext) -> None:
        """원본 배열 참조만 놓고 페이지 버퍼 해제량에 기록한다."""

        released = ctx.release_source_image()
        if released <= 0:
            return
        self._released_page_buffer_bytes += released
        logger.debug(
            "Released %.1f MiB of source image for %s (run total %.1f MiB).",
            released / (1024 * 1024),
            ctx.image_name,
            self._released_page_buffer_bytes / (1024 * 1024),
        )

    def _ensure_source_image(self, ctx: StagePageContext) -> Any:
        """감지 시점과 같은 디코드 이미지가 필요할 때 다시 읽는다."""

        if ctx.image is not None:
            return ctx.image
        if not ctx.source_decoded_sha256:
            raise RuntimeError("source_identity_missing_after_detect")

        self._admit_source_image(ctx)

        def reload_verified_source():
            try:
                self._source_image_decode_count = int(
                    getattr(self, "_source_image_decode_count", 0)
                ) + 1
                image = self.main_page.image_ctrl.load_image(ctx.image_path)
                if image is None:
                    ensure_path_materialized(ctx.image_path)
                    image = imk.read_image(ctx.image_path)
            except Exception as exc:
                if classify_memory_error(exc) == "host":
                    raise
                raise RuntimeError("source_reload_failed") from exc
            if image is None:
                raise RuntimeError("source_reload_failed")
            if decoded_image_sha256(image) != ctx.source_decoded_sha256:
                raise RuntimeError("source_changed_after_detect")
            return image

        image = self._run_with_host_memory_retry(
            ctx,
            "source image reload",
            reload_verified_source,
        )

        ctx.image = image
        return image

    def _record_stage_memory_telemetry(
        self,
        stage: str,
        pages: list[StagePageContext],
    ) -> None:
        buffer_bytes = 0
        buffered_pages = 0
        for ctx in pages:
            page_bytes = _approximate_buffer_bytes(
                {
                    "image": getattr(ctx, "image", None),
                    "inpaint_input_img": getattr(ctx, "inpaint_input_img", None),
                    "raw_mask": getattr(ctx, "raw_mask", None),
                    "mask": getattr(ctx, "mask", None),
                    "patches": getattr(ctx, "patches", None),
                    "mask_details": getattr(ctx, "mask_details", None),
                }
            )
            if page_bytes > 0:
                buffered_pages += 1
                buffer_bytes += page_bytes
        process_rss: int | None = None
        process_rss_status = "unavailable"
        process_rss_reason = "probe_failed"
        try:
            process_rss = int(psutil.Process().memory_info().rss)
            process_rss_status = "observed"
            process_rss_reason = None
        except Exception:
            pass
        available_ram: int | None = None
        available_ram_status = "unavailable"
        available_ram_reason = "probe_failed"
        try:
            available_ram = int(psutil.virtual_memory().available)
            available_ram_status = "observed"
            available_ram_reason = None
        except Exception:
            pass
        self._record_performance_workload(
            stage,
            process_rss_bytes=process_rss,
            process_rss_bytes_source="psutil.Process.memory_info.rss",
            process_rss_bytes_unit="bytes",
            process_rss_bytes_status=process_rss_status,
            process_rss_bytes_reason_code=process_rss_reason,
            available_ram_bytes=available_ram,
            available_ram_bytes_source="psutil.virtual_memory.available",
            available_ram_bytes_unit="bytes",
            available_ram_bytes_status=available_ram_status,
            available_ram_bytes_reason_code=available_ram_reason,
            full_resolution_page_buffer_count=buffered_pages,
            estimated_page_buffer_bytes=buffer_bytes,
            released_page_buffer_bytes=int(self._released_page_buffer_bytes),
        )
        logger.info(
            "Stage memory: stage=%s rss=%s available=%s page_buffers=%d "
            "estimated_buffer_bytes=%d released_bytes=%d",
            stage,
            process_rss if process_rss is not None else "unavailable",
            available_ram if available_ram is not None else "unavailable",
            buffered_pages,
            buffer_bytes,
            int(self._released_page_buffer_bytes),
        )

    def _resolve_render_future(self, pending: _PendingRenderJob) -> None:
        try:
            result = pending.future.result()
        except OperationCancelledError:
            raise
        except Exception as exc:
            if (
                not pending.retry_count
                and classify_memory_error(exc) == "host"
                and not os.path.exists(pending.render_job.output_path)
            ):
                _clear_exception_tracebacks(exc)
                retries = getattr(self, "_pending_render_memory_retries", None)
                if retries is None:
                    retries = []
                    self._pending_render_memory_retries = retries
                retries.append((pending, exc))
                return
            self._finish_render_page_bookkeeping(pending, result=None, exc=exc)
            return
        self._finish_render_page_bookkeeping(pending, result=result, exc=None)

    def _retry_queued_render_jobs(self) -> None:
        if getattr(self, "_pending_render_jobs", None):
            return
        retries = list(
            getattr(self, "_pending_render_memory_retries", []) or []
        )
        if not retries:
            return
        self._pending_render_memory_retries = []
        for pending, root_error in retries:
            self._retry_render_after_host_memory_error(pending, root_error)

    def _retry_render_after_host_memory_error(
        self,
        pending: _PendingRenderJob,
        root_error: BaseException,
    ) -> None:
        gc.collect()
        required_bytes = max(
            0,
            self._source_page_peak_bytes(pending.ctx) - pending.buffer_bytes,
        )
        self._host_memory_retry_count = int(
            getattr(self, "_host_memory_retry_count", 0)
        ) + 1
        try:
            self._wait_for_page_headroom(required_bytes, stage="render")
        except OperationCancelledError:
            raise
        except Exception as wait_error:
            exhausted = _StageHostMemoryRetryExhaustedError(
                "render",
                f"Host memory recovery failed during render: {wait_error}; "
                f"initial failure: {type(root_error).__name__}: {root_error}",
            )
            self._finish_render_page_bookkeeping(
                pending,
                result=None,
                exc=exhausted,
            )
            return
        try:
            future = self._ensure_render_executor().submit(
                run_render_job,
                pending.render_job,
            )
            pending.retry_count += 1
            pending.future = future
            while not future.done():
                self._raise_if_cancelled()
                wait({future}, timeout=0.2)
            result = future.result()
        except OperationCancelledError:
            raise
        except Exception as retry_error:
            _clear_exception_tracebacks(retry_error)
            if classify_memory_error(retry_error) == "host":
                exhausted = _StageHostMemoryRetryExhaustedError(
                    "render",
                    f"Host memory retry failed during render: "
                    f"{type(retry_error).__name__}: {retry_error}; "
                    f"initial failure: {type(root_error).__name__}: {root_error}",
                )
                self._finish_render_page_bookkeeping(
                    pending,
                    result=None,
                    exc=exhausted,
                )
            else:
                self._finish_render_page_bookkeeping(
                    pending,
                    result=None,
                    exc=retry_error,
                )
            return
        self._finish_render_page_bookkeeping(pending, result=result, exc=None)

    def _drain_render_futures(self, *, block: bool) -> None:
        """제출된 렌더 작업 중 끝난 것을 후처리한다.

        `block=False`는 인페인팅 루프의 기존 취소 체크 지점마다 얹혀 논블로킹
        으로 흘려보낸다. `block=True`(`_render_all`의 최종 드레인)는
        `modules/ocr/paddle_crop/engine.py:320-326` 관용구 그대로: 매 틱마다
        취소를 확인하며 남은 작업이 없어질 때까지 기다린다."""
        # `object.__new__`로 `__init__`을 거치지 않고 만들어진 인스턴스(단위
        # 테스트의 최소 더블)에서도 안전하도록 속성 존재를 가정하지 않는다.
        if not getattr(self, "_pending_render_jobs", None):
            self._retry_queued_render_jobs()
            return
        pending_by_future = {p.future: p for p in self._pending_render_jobs}
        if not block:
            done, _ = wait(set(pending_by_future), timeout=0)
            for future in done:
                pending = pending_by_future[future]
                self._pending_render_jobs.remove(pending)
                self._resolve_render_future(pending)
            pending_by_future.clear()
            if not self._pending_render_jobs:
                self._retry_queued_render_jobs()
            return

        remaining = set(pending_by_future)
        while remaining:
            self._raise_if_cancelled()
            done, remaining = wait(remaining, timeout=0.2, return_when=FIRST_COMPLETED)
            for future in done:
                pending = pending_by_future[future]
                self._pending_render_jobs.remove(pending)
                self._resolve_render_future(pending)
        self._raise_if_cancelled()
        pending_by_future.clear()
        self._retry_queued_render_jobs()

    def _fallback_page_image(self, ctx: StagePageContext):
        """폴백 저장에 쓸 최선의 이미지. 없으면 ``None``.

        인페인팅까지 갔다면 글자가 지워진 결과가 원본보다 낫다. 그마저 없으면
        원본이다. 버퍼는 이미 놓아준 뒤일 수 있으므로 그때는 디스크에서 다시
        읽는다. 폴백 대상은 소수라 다시 읽는 비용이 메모리를 붙들고 있는 것보다
        훨씬 싸다.
        """

        for candidate, kind in (
            (ctx.inpaint_input_img, "inpainted"),
            (ctx.image, "source"),
        ):
            if candidate is not None:
                return candidate, kind
        try:
            reloaded = self._ensure_source_image(ctx)
        except Exception:
            logger.warning(
                "Could not reload the verified source for fallback export %s.",
                ctx.image_name,
                exc_info=True,
            )
            return None, ""
        if reloaded is None:
            return None, ""
        return reloaded, "source-reloaded"

    def _write_fallback_export(
        self,
        ctx: StagePageContext,
        *,
        index: int,
        total_images: int,
        export_settings: dict[str, Any],
    ) -> bool:
        """렌더까지 가지 못한 페이지도 파일 하나를 반드시 남긴다.

        한 스테이지의 실패로 페이지가 출력에서 통째로 사라지던 동작을 막는다.
        실측으로 366장 입력에서 347장만 나온 적이 있고, 사라진 19장에는 아무런
        흔적도 남지 않았다. 품질이 떨어지는 것과 결과가 없는 것은 전혀 다르다.

        정상 렌더와 똑같은 내보내기 경로를 쓴다. 아카이브 모드에서 페이지 순서와
        파일명 규칙이 어긋나면 안 되기 때문이다.
        """

        image, kind = self._fallback_page_image(ctx)
        if image is None:
            logger.error(
                "No image available for the fallback export of %s.",
                ctx.image_name,
            )
            return False
        try:
            output_path, output_root = self._write_final_render_export(
                ctx.directory,
                ctx.export_token,
                ctx.image_path,
                image,
                # 폴백은 번역 텍스트를 얹지 않는다. 얹을 만한 상태였다면 정상
                # 렌더가 이미 성공했을 것이다.
                [],
                {},
                export_settings,
                page_index=index,
                total_pages=total_images,
            )
        except Exception:
            logger.error(
                "Fallback export failed for %s.",
                ctx.image_name,
                exc_info=True,
            )
            return False
        if not self._output_file_is_decodable(output_path):
            logger.error(
                "Fallback export is not a decodable image for %s: %s",
                ctx.image_name,
                output_path,
            )
            return False
        ctx.output_path = output_path
        ctx.output_fallback_kind = kind
        self.main_page.image_ctrl.update_processing_summary(
            ctx.image_path,
            {
                "translated_image_path": output_path,
                "translated_page_image_path": output_path,
                "export_root": output_root,
                "output_fallback_kind": kind,
                "output_fallback_reason": ctx.failed_reason or ctx.failed_stage,
            },
        )
        self._emit_benchmark_event(
            "page_output_fallback",
            image_path=ctx.image_path,
            image_index=index,
            total_images=total_images,
            fallback_kind=kind,
            failed_stage=ctx.failed_stage,
            reason=ctx.failed_reason,
            translated_image_path=output_path,
        )
        logger.warning(
            "Exported %s from its %s image: %s",
            ctx.image_name,
            kind,
            self._fallback_cause(ctx),
        )
        return True

    @staticmethod
    def _fallback_cause(ctx: StagePageContext) -> str:
        """폴백을 하게 된 이유를 사실대로 적는다.

        스테이지 실패가 기록돼 있으면 그것이 이유다. 그렇지 않은데도 출력이 없다면
        원인은 다른 곳이다 — 실측으로 366장 중 15장이 인페인팅까지 끝나고도 렌더
        결과가 기록되지 않은 채 조용히 빠졌고, 실패로 표시되지도 않았다. 그때
        "unknown stage failed" 라고 적으면 없는 실패를 지어내는 셈이 된다.
        """

        if ctx.failed_stage:
            return (
                f"the {ctx.failed_stage} stage failed: "
                f"{ctx.failed_reason or '(no reason recorded)'}"
            )
        return "no rendered output was recorded for it"

    @staticmethod
    def _output_file_is_decodable(path: str) -> bool:
        if not path:
            return False
        try:
            if not os.path.isfile(path) or os.path.getsize(path) <= 0:
                return False
            with Image.open(path) as image:
                image.load()
                return image.width > 0 and image.height > 0
        except (
            OSError,
            ValueError,
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            return False

    def _reconcile_page_outputs(
        self,
        pages: list[StagePageContext],
        *,
        export_settings: dict[str, Any],
    ) -> dict[str, Any]:
        """모든 페이지가 파일을 남겼는지 확인하고, 없으면 폴백으로 채운다.

        배치가 끝나는 시점에 입력 수와 출력 수가 같아야 한다. 어긋나면 조용히
        넘어가지 않고 배치 리포트에 올린다.
        """

        total_images = len(pages)
        fallbacks: list[dict[str, Any]] = []
        unrecoverable: list[str] = []
        missing_source_unit_indices: list[int] = []
        produced = 0
        for index, ctx in enumerate(pages):
            # 내부 기록만 믿지 않고 파일이 실제로 있는지 본다. 어느 한 경로가
            # 출력 기록을 빠뜨려도(실측으로 그런 페이지가 15장 있었다) 여기서
            # 잡힌다. 디스크에 있는 파일이 유일한 진실이다.
            if self._output_file_is_decodable(ctx.output_path):
                produced += 1
                if not ctx.failed_stage and not ctx.output_fallback_kind:
                    report = getattr(self.main_page, "batch_report_ctrl", None)
                    register = getattr(report, "register_batch_success", None)
                    if callable(register):
                        register(ctx.image_path)
                self._release_page_buffers(ctx)
                continue
            if ctx.output_path:
                logger.warning(
                    "%s recorded an output that is not on disk: %s",
                    ctx.image_name,
                    ctx.output_path,
                )
                ctx.output_path = ""
            if self._write_fallback_export(
                ctx,
                index=index,
                total_images=total_images,
                export_settings=export_settings,
            ) and self._output_file_is_decodable(ctx.output_path):
                produced += 1
                fallbacks.append(
                    {
                        "source_unit_index": index,
                        "image_name": ctx.image_name,
                        "kind": ctx.output_fallback_kind,
                        "failed_stage": ctx.failed_stage,
                        "reason": ctx.failed_reason,
                        "cause": self._fallback_cause(ctx),
                    }
                )
            else:
                unrecoverable.append(ctx.image_name)
                missing_source_unit_indices.append(index)
                ctx.output_path = ""
            self._release_page_buffers(ctx)

        summary = {
            "input_count": total_images,
            "output_count": produced,
            "fallback_count": len(fallbacks),
            "fallbacks": fallbacks,
            "missing": unrecoverable,
            "missing_source_unit_indices": missing_source_unit_indices,
        }
        self._emit_benchmark_event(
            "batch_output_reconciled",
            total_images=total_images,
            output_count=produced,
            fallback_count=len(fallbacks),
            missing_count=len(unrecoverable),
        )
        if unrecoverable:
            logger.error(
                "Batch produced %d outputs for %d input pages. Missing: %s",
                produced,
                total_images,
                ", ".join(unrecoverable),
            )
            report = getattr(self.main_page, "batch_report_ctrl", None)
            register = getattr(report, "register_preflight_error", None)
            if callable(register):
                try:
                    register(
                        self._stage_tr("출력 페이지 수가 입력과 다릅니다."),
                        self._stage_tr(
                            "입력 {input}장 중 {output}장만 저장되었습니다. "
                            "누락: {missing}"
                        )
                        .replace("{input}", str(total_images))
                        .replace("{output}", str(produced))
                        .replace("{missing}", ", ".join(unrecoverable)),
                    )
                except Exception:
                    logger.debug(
                        "Could not register the output reconciliation error.",
                        exc_info=True,
                    )
        elif fallbacks:
            logger.warning(
                "Batch produced all %d outputs, but %d came from a fallback image.",
                total_images,
                len(fallbacks),
            )
        return summary

    def _run_started_wall_text(self) -> str:
        """이번 실행이 시작된 벽시계 시각. 사용자가 버튼을 누른 시점이다."""

        tracker = getattr(self.main_page, "_automatic_progress_tracker", None)
        started = getattr(tracker, "run_started_wall", None)
        if isinstance(started, str) and started:
            return started
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def _click_to_now_seconds(self) -> float:
        """사용자가 '모두 번역'을 누른 순간부터 지금까지의 실측 경과 시간.

        파이프라인 자체 시작 시각이 아니라 클릭 시점을 기준으로 한다. 런타임
        준비(컨테이너 기동, 모델 적재)도 사용자가 기다린 시간이기 때문이다.
        """

        tracker = getattr(self.main_page, "_automatic_progress_tracker", None)
        started = getattr(tracker, "run_started_at", None)
        if isinstance(started, (int, float)):
            return max(time.monotonic() - float(started), 0.0)
        run_started = getattr(self, "_run_started_at", None)
        if isinstance(run_started, (int, float)):
            return max(time.monotonic() - float(run_started), 0.0)
        return 0.0

    def _page_outcomes(
        self,
        pages: list[StagePageContext],
        *,
        processing_status: str = "unknown",
    ) -> list[dict[str, Any]]:
        outcomes = []
        for index, ctx in enumerate(pages):
            if ctx.source_unit_outcomes is not None:
                for row in ctx.source_unit_outcomes.values():
                    row["output_unit_ids"] = []
                    row["output_group_ids"] = []
                    row["output_relation_status"] = "unavailable"
                    row["output_relation_reason_code"] = (
                        "output_relation_not_observed"
                    )
            if ctx.output_path and not ctx.output_fallback_kind:
                self._record_source_output_relations(ctx, ctx.blk_list)
            source_units = None
            source_unit_mapping_status = "unavailable"
            if ctx.source_unit_outcomes is not None:
                source_unit_mapping_status = (
                    "partially_observed"
                    if ctx.source_unit_mapping_reason_code
                    else "observed"
                )
                source_units = []
                for unit in ctx.source_unit_outcomes.values():
                    row = dict(unit)
                    if row.get("status") == "unjudged" and row.get(
                        "reason_code"
                    ) in {
                        "operation_not_observed",
                        "translation_not_observed",
                    }:
                        row["reason_code"] = (
                            "page_failure_without_unit_attribution"
                            if ctx.failed_stage
                            else "run_cancelled_before_unit_outcome"
                            if processing_status
                            in {"cancelled", "interrupted", "paused"}
                            else row.get("reason_code")
                        )
                    source_units.append(row)
            outcomes.append(
                {
                    "source_unit_index": index,
                    "image_path": ctx.image_path,
                    "image_name": ctx.image_name,
                    "output_path": ctx.output_path,
                    "output_status": "measured" if ctx.output_path else "unmeasured",
                    "fallback_kind": ctx.output_fallback_kind,
                    "failed_stage": ctx.failed_stage,
                    "failed_reason": ctx.failed_reason,
                    "no_text_detected": bool(ctx.no_text_detected),
                    "block_count": len(ctx.blk_list or []),
                    "source_unit_mapping_status": source_unit_mapping_status,
                    "source_unit_mapping_reason_code": (
                        ctx.source_unit_mapping_reason_code
                        if ctx.source_unit_mapping_reason_code
                        else None
                        if source_unit_mapping_status == "observed"
                        else "source_unit_roster_not_observed"
                    ),
                    "source_units": source_units,
                    "quality_status": (
                        "failed"
                        if ctx.failed_stage
                        else "incomplete"
                        if ctx.output_fallback_kind
                        else "completed"
                        if ctx.output_path
                        else "unjudged"
                    ),
                }
            )
        return outcomes

    def _write_run_report(
        self,
        pages: list[StagePageContext],
        *,
        output_summary: dict[str, Any],
        processing_status: str = "unknown",
        cleanup_status: str = "unknown",
        processing_error: BaseException | None = None,
        cleanup_errors: list[dict[str, str]] | None = None,
    ) -> str:
        """종료 후 실측과 페이지 결과를 배치 보고서에 넘긴다."""

        try:
            telemetry = self._performance_telemetry().snapshot()
        except Exception:
            logger.debug("Could not snapshot the run telemetry.", exc_info=True)
            telemetry = None
        terminal_status = (
            processing_status
            if processing_status in {"failed", "cancelled", "interrupted", "paused"}
            else "cleanup_failed"
            if cleanup_status == "failed"
            else "completed"
        )
        report = build_run_report(
            telemetry=telemetry,
            total_wall_sec=self._click_to_now_seconds(),
            page_outcomes=self._page_outcomes(
                pages,
                processing_status=processing_status,
            ),
            output_summary=output_summary,
            started_at_local=self._run_started_wall_text(),
            terminal_status=terminal_status,
            processing_status=processing_status,
            execution_settings_identity=(
                self._run_settings_snapshot.to_report_dict()
                if getattr(self, "_run_settings_snapshot", None) is not None
                else None
            ),
            report_status="completed",
            cleanup_status=cleanup_status,
            processing_error=(
                {
                    "error_type": type(processing_error).__name__,
                    "message": str(processing_error)[:1024],
                }
                if processing_error is not None
                else None
            ),
            cleanup_errors=cleanup_errors or [],
            telemetry_reason_code="snapshot_failed",
        )
        report_ctrl = getattr(self.main_page, "batch_report_ctrl", None)
        register = getattr(report_ctrl, "register_pipeline_run_report", None)
        if callable(register) and register(report):
            return ""
        try:
            from modules.utils.paths import get_log_dir

            path = write_run_report(report, log_dir=get_log_dir("runs"))
        except Exception:
            logger.warning("Could not write the run report.", exc_info=True)
            path = ""
        if path:
            logger.info(
                "Run finished in %s for %d page(s); report at %s",
                report.get("total_wall_text", "?"),
                int(report.get("page_count", 0) or 0),
                path,
            )
        return path

    def _finalize_batch_run(
        self,
        *,
        pages: list[StagePageContext],
        policy: dict[str, Any],
        batch_completed: bool,
        processing_status: str,
        processing_error: BaseException | None,
        output_summary: dict[str, Any],
        autosave_deferral_started: bool,
        runtime_cleanup_needed: bool,
    ) -> None:
        self._record_performance_workload(
            "pipeline",
            host_memory_admission_count=int(
                getattr(self, "_host_memory_admission_count", 0)
            ),
            host_memory_admission_probe_count=int(
                getattr(self, "_host_memory_admission_probe_count", 0)
            ),
            host_memory_estimated_peak_bytes=int(
                getattr(self, "_host_memory_estimated_peak_bytes", 0)
            ),
            host_memory_retry_count=int(
                getattr(self, "_host_memory_retry_count", 0)
            ),
            host_memory_retry_exhausted_page_count=int(
                getattr(self, "_host_memory_retry_exhausted_page_count", 0)
            ),
            host_memory_wait_count=int(
                getattr(self, "_host_memory_wait_count", 0)
            ),
            host_memory_wait_checks=int(
                getattr(self, "_host_memory_wait_checks", 0)
            ),
            host_memory_wait_seconds=float(
                getattr(self, "_host_memory_wait_seconds", 0.0)
            ),
            host_memory_render_owner_count_peak=int(
                getattr(self, "_host_memory_render_owner_count_peak", 0)
            ),
            host_memory_render_owner_bytes_considered=int(
                getattr(self, "_host_memory_render_owner_bytes_considered", 0)
            ),
            source_image_decode_count=int(
                getattr(self, "_source_image_decode_count", 0)
            ),
            gemma_text_only_image_skip_count=int(
                getattr(self, "_gemma_text_only_image_skip_count", 0)
            ),
            gemma_run_ensure_verified_skip_count=int(
                getattr(
                    self,
                    "_stage_gemma_runtime_ensure_metrics",
                    {},
                ).get("verified_skip_count", 0)
            ),
            gemma_run_ensure_fallback_count=int(
                getattr(
                    self,
                    "_stage_gemma_runtime_ensure_metrics",
                    {},
                ).get("fallback_ensure_count", 0)
            ),
        )
        cleanup_exceptions: list[BaseException] = []
        cleanup_errors: list[dict[str, str]] = []

        def run_cleanup_step(name: str, action: Callable[[], Any]) -> None:
            try:
                action()
            except Exception as cleanup_error:
                cleanup_exceptions.append(cleanup_error)
                cleanup_errors.append(
                    {
                        "step": name,
                        "error_type": type(cleanup_error).__name__,
                        "message": str(cleanup_error)[:1024],
                    }
                )
                logger.warning("Batch cleanup step %s failed.", name, exc_info=True)

        run_cleanup_step("persist_stage_rates", self._persist_stage_rates)
        run_cleanup_step(
            "restore_stage_gemma_runtime_ensure_callbacks",
            self._restore_stage_gemma_runtime_ensure_callbacks,
        )
        run_cleanup_step("shutdown_page_cache_executor", self._shutdown_page_cache_executor)
        run_cleanup_step(
            "shutdown_render_executor",
            lambda: self._shutdown_render_executor(raise_on_failure=True),
        )
        detector_cache = getattr(
            getattr(self, "block_detection", None),
            "block_detector_cache",
            None,
        )
        detector_release = getattr(detector_cache, "release", None)
        if callable(detector_release):
            run_cleanup_step("release_detector_cache", detector_release)
        for index, ctx in enumerate(pages):
            run_cleanup_step(
                f"release_page_buffers_{index}",
                lambda ctx=ctx: self._release_page_buffers(ctx),
            )
        project_ctrl = getattr(self.main_page, "project_ctrl", None)
        if autosave_deferral_started and project_ctrl is not None:
            run_cleanup_step(
                "end_batch_autosave_deferral",
                lambda: project_ctrl.end_batch_autosave_deferral(
                    pages[-1].image_path if pages else ""
                ),
            )
        if hasattr(self, "_prewarm_executor") or hasattr(self, "_prewarm_jobs"):
            run_cleanup_step("shutdown_prewarm_executor", self._shutdown_prewarm_executor)
        if runtime_cleanup_needed:
            run_cleanup_step(
                "shutdown_managed_runtimes",
                lambda: self._shutdown_managed_runtimes(
                    context="terminal cleanup",
                    preserve_sleeping_paddle=batch_completed,
                    raise_on_failure=True,
                    ocr_service=self._ocr_runtime_service_name(
                        str(policy.get("primary_ocr_engine", ""))
                    ),
                ),
            )
        self._progress_image_path = None
        if processing_status == "running":
            processing_status = "completed" if batch_completed else "failed"
        cleanup_status = "failed" if cleanup_exceptions else "completed"
        try:
            self._write_run_report(
                pages,
                output_summary=output_summary,
                processing_status=processing_status,
                cleanup_status=cleanup_status,
                processing_error=processing_error,
                cleanup_errors=cleanup_errors,
            )
        except Exception as report_error:
            logger.warning("Could not finalize the run report.", exc_info=True)
            report_ctrl = getattr(self.main_page, "batch_report_ctrl", None)
            mark_failed = getattr(report_ctrl, "mark_pipeline_run_report_failed", None)
            if callable(mark_failed):
                mark_failed(report_error)
        if cleanup_exceptions and processing_status == "completed":
            raise cleanup_exceptions[0]

    def _render_all(self, pages: list[StagePageContext]) -> None:
        # 대부분의 렌더는 이미 인페인팅 sweep 동안 전용 워커에서 끝나 있다
        # (`_submit_or_inline_render`가 `_inpaint_pages`에서 페이지별로 제출).
        # 여기 남는 시간이 곧 **융합이 숨기지 못한 렌더 잔량**이다. 이상적으로는
        # 마지막 한두 페이지분이지만, 렌더가 인페인팅보다 느려지면 큐가 쌓여
        # 이 값이 커진다. 그때는 인페인팅을 더 줄여도 전체 시간이 줄지 않는다.
        pending = len(getattr(self, "_pending_render_jobs", []) or [])
        started_at = time.monotonic()
        try:
            self._drain_render_futures(block=True)
        finally:
            elapsed = max(0.0, time.monotonic() - started_at)
            self._record_performance_detail(
                stage="render",
                operation="tail_drain",
                elapsed_ms=elapsed * 1000.0,
                workload={"pending_at_drain": pending},
            )
            if elapsed > 1.0:
                logger.info(
                    "Render tail drain took %.1fs with %d job(s) still queued; "
                    "that is render time the inpaint sweep could not hide.",
                    elapsed,
                    pending,
                )

    def batch_process(
        self,
        selected_paths: list[str] | None = None,
        *,
        execution_settings: StageBatchedExecutionSettings | None = None,
        run_lock_token: object | None = None,
    ):
        run_lock = getattr(self, "_stage_run_lock", None)
        if run_lock is None:
            run_lock = threading.Lock()
            self._stage_run_lock = run_lock
        owns_reservation = run_lock_token is None
        if run_lock_token is None:
            if not run_lock.acquire(blocking=False):
                raise RuntimeError(
                    QCoreApplication.translate(
                        "StageBatchedProcessor",
                        "A Stage-Batched run is already active.",
                    )
                )
            run_lock_token = object()
            self._stage_run_lock_token = run_lock_token
        elif (
            getattr(self, "_stage_run_lock_token", None) is not run_lock_token
            or not run_lock.locked()
        ):
            raise RuntimeError(
                QCoreApplication.translate(
                    "StageBatchedProcessor",
                    "The Stage-Batched run could not start with the captured settings.",
                )
            )
        cache_scope = uuid.uuid4().hex
        self._stage_factory_cache_scope = cache_scope
        try:
            return self._batch_process_owned(
                selected_paths,
                execution_settings=execution_settings,
            )
        finally:
            try:
                self._restore_stage_gemma_runtime_ensure_callbacks()
            finally:
                try:
                    OCRFactory.release_cache_scope(cache_scope)
                finally:
                    try:
                        TranslationFactory.release_cache_scope(cache_scope)
                    finally:
                        self._stage_factory_cache_scope = None
                        self._run_settings_snapshot = None
                        self._ocr_dispatch_identity = None
                        if owns_reservation:
                            self.release_execution_reservation(run_lock_token)

    def _batch_process_owned(
        self,
        selected_paths: list[str] | None = None,
        *,
        execution_settings: StageBatchedExecutionSettings | None = None,
    ):
        # A completed run sets its render token during teardown. Render jobs
        # capture that Event at submission, so a new run needs a fresh token;
        # clearing the old one could wake a retiring job.
        self._render_cancel_event = threading.Event()
        image_list = list(
            selected_paths if selected_paths is not None else self.main_page.image_files
        )
        snapshot = (
            execution_settings.clone()
            if execution_settings is not None
            else (
                self.capture_execution_settings(image_list)
                if image_list and self.can_capture_execution_settings()
                else None
            )
        )
        if snapshot is not None and any(path not in snapshot.page_languages for path in image_list):
            raise RuntimeError(
                QCoreApplication.translate(
                    "StageBatchedProcessor",
                    "The Stage-Batched run could not start with the captured settings.",
                )
            )
        settings_page = (
            snapshot.settings_page if snapshot is not None else self._settings_page()
        )
        workflow_getter = getattr(settings_page, "get_workflow_mode", None)
        if (
            snapshot is None
            and image_list
            and callable(workflow_getter)
            and workflow_getter() == STAGE_BATCHED_WORKFLOW_MODE
        ):
            raise RuntimeError(
                QCoreApplication.translate(
                    "StageBatchedProcessor",
                    "The Stage-Batched run could not start with the captured settings.",
                )
            )
        if snapshot is not None:
            if settings_page.get_workflow_mode() != STAGE_BATCHED_WORKFLOW_MODE:
                raise RuntimeError(
                    QCoreApplication.translate(
                        "StageBatchedProcessor",
                        "The Stage-Batched run could not start with the captured settings.",
                    )
                )
            source_languages = dict.fromkeys(
                source for source, _ in snapshot.page_languages.values()
            )
        else:
            current_source = str(
                getattr(
                    getattr(self.main_page, "s_combo", None),
                    "currentText",
                    lambda: "",
                )()
                or ""
            )
            ensure_page_state = getattr(
                getattr(self.main_page, "image_ctrl", None),
                "ensure_page_state",
                None,
            )
            image_states = getattr(self.main_page, "image_states", {})
            resolved_sources = []
            for path in image_list:
                page_state = (
                    ensure_page_state(path)
                    if callable(ensure_page_state)
                    else image_states.get(path, {})
                ) or {}
                source = str(page_state.get("source_lang") or current_source)
                if source:
                    resolved_sources.append(source)
            source_languages = tuple(dict.fromkeys(resolved_sources))
        language_mapping = (
            snapshot.language_mapping
            if snapshot is not None
            else getattr(self.main_page, "lang_mapping", {})
        )
        for source_language in source_languages:
            assert_selected_windows_models_installed(
                settings_page,
                language_mapping.get(source_language, source_language),
            )
        self._run_settings_snapshot = snapshot
        total_images = len(image_list)
        self._run_started_at = time.monotonic()
        self._page_started_at = None
        self._progress_image_path = None
        batch_completed = False
        processing_status = "running"
        processing_error: BaseException | None = None
        output_summary: dict[str, Any] = {
            "input_count": total_images,
            "output_count": None,
            "fallback_count": None,
            "fallbacks": None,
            "missing": None,
        }
        autosave_deferral_started = False
        runtime_cleanup_needed = False
        benchmark_stage_ceiling: str | None = None
        pages: list[StagePageContext] = []
        policy: dict[str, Any] = {}
        self._project_checkpoint_store = None
        self._project_checkpoint_page_keys = []
        try:
            self._emit_benchmark_event("batch_run_start", total_images=total_images)
            benchmark_stage_ceiling = self._benchmark_stage_ceiling()
            reset_output_reservations = getattr(
                self.main_page,
                "reset_automatic_output_reservations",
                None,
            )
            if callable(reset_output_reservations):
                reset_output_reservations()
            self._recent_page_durations.clear()
            self._released_page_buffer_bytes = 0
            self._host_memory_admission_count = 0
            self._host_memory_admission_probe_count = 0
            self._host_memory_estimated_peak_bytes = 0
            self._host_memory_retry_count = 0
            self._host_memory_retry_exhausted_page_count = 0
            self._host_memory_wait_count = 0
            self._host_memory_wait_checks = 0
            self._host_memory_wait_seconds = 0.0
            self._host_memory_render_owner_count_peak = 0
            self._host_memory_render_owner_bytes_considered = 0
            self._source_image_decode_count = 0
            self._gemma_text_only_image_skip_count = 0
            self._stage_gemma_runtime_ensure_metrics = {}
            self._stage_gemma_runtime_ensure_originals = []
            self._paddleocr_cache_store = None
            self._paddleocr_cache_identity = None
            self._ocr_dispatch_identity = None
            self._render_context_cache = None
            self._record_performance_workload(
                "pipeline",
                page_count=total_images,
                workflow_mode="stage_batched",
            )
            resource_plan_getter = getattr(
                self.main_page.file_handler,
                "image_resource_plan",
                None,
            )
            self._reset_prewarm_lifecycle()
            pdf_preflight = getattr(
                self.main_page.file_handler, "preflight_for_processing", None
            )
            pdf_count = (
                pdf_preflight(
                    image_list,
                    should_cancel=lambda: bool(
                        getattr(
                            self.main_page,
                            "is_current_task_cancelled",
                            lambda: False,
                        )()
                    ),
                )
                if callable(pdf_preflight)
                else 0
            )
            if pdf_count:
                logger.info(
                    "Validated %d PDF-backed pages before stage-batched processing.",
                    pdf_count,
                )
                warnings = self.main_page.file_handler.get_pdf_import_warnings(image_list)
                if warnings:
                    pages_text = ", ".join(
                        str(item["page_number"]) for item in warnings
                    )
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
                        ).replace("{pages}", pages_text).replace("{sizes}", sizes),
                    )
            if callable(resource_plan_getter):
                resource_plan = resource_plan_getter()
                self._record_performance_workload(
                    "pipeline",
                    page_count=int(getattr(resource_plan, "page_count", total_images)),
                    largest_page_pixels=int(getattr(resource_plan, "largest_pixels", 0)),
                    largest_page_peak_bytes=int(
                        getattr(resource_plan, "largest_page_peak_bytes", 0)
                    ),
                )
            with self._measure_performance(
                stage="pipeline",
                operation="prepare_work_context",
                workload={"page_count": total_images},
                node_id="pipeline.prepare",
            ):
                pages = self._load_page_contexts(image_list)
                policy = self._ensure_stage_policy(pages)
                self._project_checkpoint_store = open_stage_checkpoint_store(
                    self.main_page,
                    image_paths=image_list,
                    settings_identity_sha256=str(
                        getattr(self._run_settings_snapshot, "identity_sha256", "")
                        or ""
                    ),
                    initialize=True,
                    settings_page=settings_page,
                )
            self._project_checkpoint_page_keys = (
                [
                    project_checkpoint_page_key(self.main_page, image_path)
                    for image_path in image_list
                ]
                if self._project_checkpoint_store is not None
                else []
            )
        except OperationCancelledError as exc:
            checker = getattr(self.main_page, "is_current_task_cancelled", None)
            try:
                requested = bool(checker()) if callable(checker) else bool(self._is_cancelled())
            except Exception:
                requested = False
            if requested:
                processing_status = (
                    "paused"
                    if bool(getattr(self.main_page, "_batch_pause_requested", False))
                    and not bool(getattr(self.main_page, "_batch_cancel_requested", False))
                    else "cancelled"
                )
                try:
                    self._emit_benchmark_event(
                        "batch_run_cancelled", total_images=total_images
                    )
                except Exception:
                    logger.debug(
                        "Could not record the cancelled preparation event.",
                        exc_info=True,
                    )
            else:
                processing_status = "failed"
                processing_error = exc
                try:
                    self._emit_benchmark_event(
                        "batch_run_failed",
                        total_images=total_images,
                        reason=f"{type(exc).__name__}: {exc}",
                    )
                except Exception:
                    logger.debug(
                        "Could not record the failed preparation event.",
                        exc_info=True,
                    )
            try:
                self._finalize_batch_run(
                    pages=pages,
                    policy=policy,
                    batch_completed=False,
                    processing_status=processing_status,
                    processing_error=processing_error,
                    output_summary=output_summary,
                    autosave_deferral_started=False,
                    runtime_cleanup_needed=runtime_cleanup_needed,
                )
            finally:
                self._run_settings_snapshot = None
            if not requested:
                raise RuntimeError(str(exc) or "Unexpected preparation cancellation") from exc
            raise
        except Exception as exc:
            processing_status = "failed"
            processing_error = exc
            try:
                self._emit_benchmark_event(
                    "batch_run_failed",
                    total_images=total_images,
                    reason=f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                logger.debug("Could not record the failed preparation event.", exc_info=True)
            try:
                self._finalize_batch_run(
                    pages=pages,
                    policy=policy,
                    batch_completed=False,
                    processing_status=processing_status,
                    processing_error=processing_error,
                    output_summary=output_summary,
                    autosave_deferral_started=False,
                    runtime_cleanup_needed=runtime_cleanup_needed,
                )
            finally:
                self._run_settings_snapshot = None
            raise
        try:
            self._raise_if_cancelled()
            runtime_cleanup_needed = True
            with self._measure_performance(
                stage="pipeline",
                operation="runtime_startup_preflight",
                node_id="pipeline.runtime_preflight",
                dependencies=("pipeline.prepare",),
            ):
                self._shutdown_managed_runtimes(
                    context="batch startup preflight",
                    raise_on_failure=True,
                    preserve_sleeping_paddle=True,
                    ocr_service=self._ocr_runtime_service_name(
                        str(policy.get("primary_ocr_engine", ""))
                    ),
                )
            self._raise_if_cancelled()
            # 모델은 올리지 않고 OCR Router 컨테이너만 미리 띄운다. 검출 sweep 과
            # 겹치며, `--no-models-autoload` 라서 모델 적재 baseline 을 오염시키지
            # 않는다. 컨테이너 기동 6~8초를 검출 뒤에서 앞으로 당긴다.
            self._start_ocr_container_prewarm(policy)
            with self._measure_performance(
                stage="detect",
                operation="stage_window",
                workload={"page_count": total_images},
                node_id="stage.detect",
                dependencies=("pipeline.runtime_preflight",),
                service="detector",
            ):
                self._detect_all(pages, policy)
            source_pixels = sum(
                max(0, int(getattr(ctx, "source_pixel_count", 0) or 0))
                for ctx in pages
            )
            detected_blocks = sum(
                len(getattr(ctx, "blk_list", []) or []) for ctx in pages
            )
            self._record_performance_workload(
                "detect",
                page_count=total_images,
                source_megapixels=source_pixels / 1_000_000.0,
                detected_block_count=detected_blocks,
            )
            self._sample_performance_resources("detect_stage_end")
            self._record_stage_memory_telemetry("detect", pages)
            self._raise_if_cancelled()
            # GPU detection can keep an ONNX session resident.  Delay model
            # prewarm until it completes so the model-start baseline and the
            # exclusive runtime handoff are not contaminated by concurrent
            # detector inference.
            # 컨테이너 기동이 끝난 뒤에 모델 적재로 넘어간다. 같은 코디네이터를 두
            # 스레드가 동시에 만지지 않게 한다.
            self._await_ocr_container_prewarm()
            self._start_ocr_prewarm(policy)
            # Gemma GGUF 를 페이지 캐시로 끌어올리는 작업을 여기서 띄운다. OCR sweep
            # 과 겹치며, 디스크에서 RAM 으로만 옮기므로 OCR 이 쥔 VRAM 과 다투지
            # 않는다. 번역 단계에서 mmap 이 전부 캐시 적중이 되어 첫 실행 적재가
            # 44초에서 재실행 수준으로 내려간다.
            self._start_gemma_page_cache_prefetch()
            self._raise_if_cancelled()
            with self._measure_performance(
                stage="ocr",
                operation="stage_window",
                workload={
                    "page_count": total_images,
                    "detected_block_count": detected_blocks,
                },
                node_id="stage.ocr",
                dependencies=("stage.detect",),
                service=self._ocr_runtime_service_name(
                    str(policy.get("primary_ocr_engine", ""))
                ),
            ):
                self._ocr_all(pages, policy)
            ocr_blocks = sum(
                len(getattr(ctx, "blk_list", []) or []) for ctx in pages
            )
            self._record_performance_workload(
                "ocr",
                page_count=total_images,
                block_count=ocr_blocks,
                runtime_required=bool(ocr_blocks),
            )
            self._sample_performance_resources("ocr_stage_end")
            self._record_stage_memory_telemetry("ocr", pages)
            self._raise_if_cancelled()
            if benchmark_stage_ceiling == "ocr":
                self._complete_ocr_stage_ceiling(pages)
                self._emit_benchmark_event(
                    "batch_run_done",
                    total_images=total_images,
                    stage_ceiling="ocr",
                )
                batch_completed = True
                return
            for ctx in pages:
                if getattr(ctx, "failed_stage", "") or getattr(
                    ctx,
                    "no_text_detected",
                    False,
                ):
                    ctx.translation_blocks = []
                    continue
                ctx.translation_blocks = select_translate_inpaint_blocks(
                    getattr(ctx, "blk_list", []) or []
                )
            translation_blocks = sum(
                len(getattr(ctx, "translation_blocks", []) or [])
                for ctx in pages
            )
            source_character_count = 0
            for ctx in pages:
                for block in getattr(ctx, "translation_blocks", []) or []:
                    block_text = getattr(block, "text", "") or ""
                    if isinstance(block_text, (list, tuple)):
                        source_character_count += sum(
                            len(str(item or "")) for item in block_text
                        )
                    else:
                        source_character_count += len(str(block_text))
            with self._measure_performance(
                stage="translate",
                operation="stage_window",
                workload={
                    "page_count": total_images,
                    "block_count": translation_blocks,
                    "source_character_count": source_character_count,
                },
                node_id="stage.translate",
                dependencies=("stage.ocr",),
                service="gemma",
            ):
                self._translate_all(pages)
            self._record_performance_workload(
                "translate",
                page_count=total_images,
                block_count=translation_blocks,
                source_character_count=source_character_count,
            )
            self._sample_performance_resources("translate_stage_end")
            self._record_stage_memory_telemetry("translate", pages)
            self._raise_if_cancelled()
            # 번역이 끝나면 Router 컨테이너를 완전히 정지한다. 예전에는 OCR sweep
            # 뒤에도 컨테이너를 살려둔 채 인페인팅 sweep 전체(실측 467초)를 지나서,
            # 아무 모델도 없는 컨테이너가 CUDA 컨텍스트로 약 278 MiB 를 붙들고
            # 있었다. LaMa 가 그만큼 못 쓴다.
            self._release_gemma_before_inpainter()
            # Phase 3a: 인페인팅+렌더 융합 sweep 동안 페이지별 자동저장을
            # 억제하고 sweep 종료 시 1회로 합친다 (finally 블록에서 해제).
            project_ctrl = getattr(self.main_page, "project_ctrl", None)
            if project_ctrl is not None:
                project_ctrl.begin_batch_autosave_deferral()
                autosave_deferral_started = True
            with self._measure_performance(
                stage="inpaint",
                operation="stage_window",
                workload={"page_count": total_images, "block_count": ocr_blocks},
                node_id="stage.inpaint",
                dependencies=("stage.translate",),
                service="inpainter",
            ):
                self._inpaint_all(pages)
            # 마스크는 페이지가 끝나는 즉시 놓아준다. 집계는 놓아주기 전에 옮겨
            # 담아둔 값을 쓰고, 아직 살아 있는 페이지만 그 자리에서 센다.
            mask_pixels = sum(
                int(ctx.mask_pixel_count)
                if getattr(ctx, "mask", None) is None
                else int(np.count_nonzero(ctx.mask))
                for ctx in pages
            )
            inpaint_roi_count = sum(
                len(
                    list(
                        dict(getattr(ctx, "inpaint_diagnostics", {}) or {}).get(
                            "model_call_diagnostics",
                            [],
                        )
                        or []
                    )
                )
                for ctx in pages
            )
            self._record_performance_workload(
                "inpaint",
                page_count=total_images,
                mask_pixel_count=mask_pixels,
                roi_count=inpaint_roi_count,
            )
            self._sample_performance_resources("inpaint_stage_end")
            self._record_stage_memory_telemetry("inpaint", pages)
            self._raise_if_cancelled()
            with self._measure_performance(
                stage="render",
                operation="stage_window",
                workload={
                    "page_count": total_images,
                    "block_count": ocr_blocks,
                    "source_megapixels": source_pixels / 1_000_000.0,
                },
                node_id="stage.render",
                dependencies=("stage.inpaint",),
                service="cpu_render",
            ):
                self._render_all(pages)
            self._record_performance_workload(
                "render",
                page_count=total_images,
                block_count=ocr_blocks,
                source_megapixels=source_pixels / 1_000_000.0,
            )
            self._sample_performance_resources("render_stage_end")
            self._record_stage_memory_telemetry("render", pages)
            # 한 스테이지의 실패로 페이지가 출력에서 사라지지 않게, 아직 파일을
            # 남기지 못한 페이지를 여기서 마지막으로 채운다.
            output_summary = self._reconcile_page_outputs(
                pages,
                export_settings=self._effective_export_settings(
                    self._settings_page()
                ),
            )
            if int(output_summary.get("output_count", 0)) != total_images:
                raise RuntimeError(
                    self._stage_tr("출력 페이지 수가 입력과 다릅니다.")
                    + f" {output_summary.get('output_count', 0)}/{total_images}"
                )
            self._emit_benchmark_event(
                "batch_run_done",
                total_images=total_images,
                output_count=int(output_summary.get("output_count", 0)),
                fallback_count=int(output_summary.get("fallback_count", 0)),
            )
            batch_completed = True
            processing_status = "completed"
        except OperationCancelledError as exc:
            checker = getattr(self.main_page, "is_current_task_cancelled", None)
            try:
                requested = bool(checker()) if callable(checker) else bool(self._is_cancelled())
            except Exception:
                requested = False
            if not requested:
                processing_status = "failed"
                processing_error = exc
                try:
                    self._emit_benchmark_event(
                        "batch_run_failed",
                        total_images=total_images,
                        reason=f"Unexpected render cancellation: {exc}",
                    )
                except Exception:
                    logger.debug(
                        "Could not record the failed run event.",
                        exc_info=True,
                    )
                raise RuntimeError(str(exc) or "Unexpected render cancellation") from exc
            processing_status = (
                "paused"
                if bool(getattr(self.main_page, "_batch_pause_requested", False))
                and not bool(getattr(self.main_page, "_batch_cancel_requested", False))
                else "cancelled"
            )
            try:
                self._emit_benchmark_event(
                    "batch_run_cancelled",
                    total_images=total_images,
                )
            except Exception:
                logger.debug(
                    "Could not record the cancelled run event.",
                    exc_info=True,
                )
            return
        except Exception as exc:
            processing_status = "failed"
            processing_error = exc
            try:
                self._emit_benchmark_event(
                    "batch_run_failed",
                    total_images=total_images,
                    reason=f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                logger.debug(
                    "Could not record the failed run event.",
                    exc_info=True,
                )
            raise
        finally:
            try:
                self._finalize_batch_run(
                    pages=pages,
                    policy=policy,
                    batch_completed=batch_completed,
                    processing_status=processing_status,
                    processing_error=processing_error,
                    output_summary=output_summary,
                    autosave_deferral_started=autosave_deferral_started,
                    runtime_cleanup_needed=runtime_cleanup_needed,
                )
            finally:
                self._run_settings_snapshot = None

    def _complete_ocr_stage_ceiling(self, pages: list[StagePageContext]) -> None:
        total_images = len(pages)
        for index, ctx in enumerate(pages):
            if ctx.failed_stage:
                continue
            self.main_page.image_ctrl.update_processing_summary(
                ctx.image_path,
                {"benchmark_stage_ceiling": "ocr"},
            )
            self._emit_benchmark_event(
                "page_done",
                image_path=ctx.image_path,
                image_index=index,
                total_images=total_images,
                block_count=len(ctx.blk_list or []),
                patch_count=0,
                stage_ceiling="ocr",
                **ctx.page_ocr_metrics,
            )
            self._log_page_done(index, total_images, ctx.image_path)
            self.emit_progress(index, total_images, 10, 10, False, stage_name='save-and-finish')
