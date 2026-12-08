import hashlib
import logging
import numpy as np
from contextlib import contextmanager
from typing import Any, Callable, Iterable
from PySide6.QtCore import QCoreApplication

from ..utils.textblock import TextBlock
from ..utils.device import resolve_device
from .local_runtime import LocalGemmaRuntimeManager
from .base import LLMTranslation
from .factory import TranslationFactory
from .translation_memory import (
    DEFAULT_RESULT_CACHE_LIMIT,
    DEFAULT_TM_CANDIDATE_LIMIT,
    TranslationMemoryStore,
)
from ..utils.project_glossary import (
    normalize_project_glossary,
    project_glossary_sha256,
)

logger = logging.getLogger(__name__)


class Translator:
    """
    Main translator class that orchestrates the translation process.
    
    Supports multiple translation engines including:
    - Traditional translators (e.g Google, Microsoft, DeepL, Yandex)
    - LLM-based translators (e.g GPT, Claude, Gemini, Deepseek, Custom Service, Custom Local Server(Gemma))
    """
    
    def __init__(
        self,
        main_page,
        source_lang: str = "",
        target_lang: str = "",
        *,
        project_glossary: list[dict[str, str]] | None = None,
        settings_page=None,
        language_mapping: dict[str, str] | None = None,
        factory_cache_scope: str | None = None,
        runtime_identity_observer: Callable[[dict[str, Any]], None] | None = None,
    ):
        """
        Initialize translator with settings and languages.
        
        Args:
            main_page: Main application page with settings
            source_lang: Source language name (localized)
            target_lang: Target language name (localized)
        """
        self.main_page = main_page
        self.settings = settings_page or main_page.settings_page
        self._runtime_identity_observer = runtime_identity_observer
        language_mapping = (
            main_page.lang_mapping if language_mapping is None else language_mapping
        )
        
        self.translator_key = self._get_translator_key(self.settings.get_tool_selection('translator'))
        
        self.source_lang = source_lang
        self.source_lang_en = language_mapping.get(self.source_lang, self.source_lang)
        self.target_lang = target_lang
        self.target_lang_en = language_mapping.get(self.target_lang, self.target_lang)

        self._local_gemma_runtime_manager: LocalGemmaRuntimeManager | None = None
        if self.translator_key == "Custom Local Server(Gemma)":
            runtime_manager = getattr(main_page, "local_translation_runtime_manager", None)
            if not isinstance(runtime_manager, LocalGemmaRuntimeManager):
                runtime_manager = LocalGemmaRuntimeManager()
                main_page.local_translation_runtime_manager = runtime_manager
            self._local_gemma_runtime_manager = runtime_manager
        
        # Create appropriate engine using factory
        factory_options = (
            {"cache_scope": factory_cache_scope}
            if factory_cache_scope
            else {}
        )
        self.engine = TranslationFactory.create_engine(
            self.settings,
            self.source_lang_en,
            self.target_lang_en,
            self.translator_key,
            **factory_options,
        )
        self.translation_cache_identity = getattr(
            self.engine,
            "_factory_cache_key",
            None,
        )
        
        # Track engine type for method dispatching
        self.is_llm_engine = isinstance(self.engine, LLMTranslation)
        raw_glossary = (
            getattr(main_page, "project_glossary", [])
            if project_glossary is None
            else project_glossary
        )
        self.project_glossary = (
            normalize_project_glossary(raw_glossary)
            if self.is_llm_engine
            else []
        )
        self._configure_local_gemma_engine()

    def release_managed_batch_model(self) -> None:
        runtime = self._local_gemma_runtime_manager
        if runtime is not None and runtime.should_manage_server(self.settings):
            runtime.shutdown()

    def _translation_memory_settings(self) -> dict:
        getter = getattr(self.settings, "get_translation_memory_settings", None)
        if callable(getter):
            try:
                values = dict(getter() or {})
            except Exception:
                logger.warning(
                    "Unable to read translation-memory settings; using safe defaults.",
                    exc_info=True,
                )
                values = {}
        else:
            values = {}
        values.setdefault("persistent_cache_enabled", True)
        values.setdefault("exact_tm_enabled", True)
        values.setdefault("result_cache_limit", DEFAULT_RESULT_CACHE_LIMIT)
        values.setdefault("candidate_limit", DEFAULT_TM_CANDIDATE_LIMIT)
        return values

    def _configure_local_gemma_engine(self) -> None:
        runtime_manager = self._local_gemma_runtime_manager
        if runtime_manager is None:
            return
        configure_runtime = getattr(self.engine, "configure_runtime_hooks", None)
        configure_memory = getattr(self.engine, "configure_translation_memory", None)
        if not callable(configure_runtime) or not callable(configure_memory):
            return

        memory_settings = self._translation_memory_settings()
        store = getattr(self.main_page, "translation_memory_store", None)
        if not isinstance(store, TranslationMemoryStore):
            store = TranslationMemoryStore(
                result_cache_limit=int(memory_settings["result_cache_limit"]),
                candidate_limit=int(memory_settings["candidate_limit"]),
            )
            self.main_page.translation_memory_store = store
        else:
            store.configure_limits(
                result_cache_limit=int(memory_settings["result_cache_limit"]),
                candidate_limit=int(memory_settings["candidate_limit"]),
            )

        configure_memory(store, memory_settings)
        observer = self._runtime_identity_observer
        cache_policy = getattr(self.settings, "can_cache_stage", None)
        runtime_cache_allowed = (
            not callable(cache_policy) or cache_policy("translate")
        )

        def runtime_identity_provider():
            if not runtime_cache_allowed:
                return None
            return runtime_manager.get_translation_cache_identity(self.settings)

        def inference_lease_factory(api_base_url: str, model_name: str):
            if observer is None:
                return runtime_manager.router_inference_lease(
                    self.settings,
                    expected_api_base_url=api_base_url,
                    expected_model=model_name,
                )

            @contextmanager
            def observed_lease():
                with runtime_manager.router_inference_lease(
                    self.settings,
                    expected_api_base_url=api_base_url,
                    expected_model=model_name,
                ) as identity:
                    if isinstance(identity, dict):
                        observer(identity)
                    yield identity

            return observed_lease()

        configure_runtime(
            ensure_runtime=lambda: runtime_manager.ensure_server(
                self.settings,
                progress_callback=getattr(
                    self.main_page,
                    "report_runtime_progress",
                    None,
                ),
                cancel_checker=getattr(
                    self.main_page,
                    "is_current_task_cancelled",
                    None,
                ),
            ),
            runtime_identity_provider=runtime_identity_provider,
            runtime_instance_provider=lambda: runtime_manager.get_managed_runtime_instance_identity(
                self.settings
            ),
            inference_lease_factory=inference_lease_factory,
            cancel_checker=getattr(
                self.main_page,
                "is_current_task_cancelled",
                None,
            ),
        )
    
    def _get_translator_key(self, localized_translator: str) -> str:
        """
        Map localized translator names to standard keys.
        
        Args:
            localized_translator: Translator name in UI language
            
        Returns:
            Standard translator key
        """
        translator_map = {
            self.settings.ui.tr("Custom Service"): "Custom Service",
            self.settings.ui.tr("Custom Local Server(Gemma)"): "Custom Local Server(Gemma)",
            self.settings.ui.tr("Custom Local Server"): "Custom Local Server(Gemma)",
            self.settings.ui.tr("Deepseek-v3"): "Deepseek-v3",
            self.settings.ui.tr("GPT-4.1"): "GPT-4.1",
            self.settings.ui.tr("GPT-4.1-mini"): "GPT-4.1-mini",
            self.settings.ui.tr("Claude-4.6-Sonnet"): "Claude-4.6-Sonnet",
            self.settings.ui.tr("Claude-4.5-Haiku"): "Claude-4.5-Haiku",
            self.settings.ui.tr("Gemini-3.0-Flash"): "Gemini-3.0-Flash",
            self.settings.ui.tr("Gemini-2.5-Pro"): "Gemini-2.5-Pro",
            self.settings.ui.tr("Microsoft Translator"): "Microsoft Translator",
            self.settings.ui.tr("DeepL"): "DeepL",
            self.settings.ui.tr("Yandex"): "Yandex"
        }
        return translator_map.get(localized_translator, localized_translator)
    
    def _get_english_lang(self, main_page, translated_lang: str) -> str:
        """
        Get English language name from localized language name.
        
        Args:
            main_page: Main application page with language mapping
            translated_lang: Language name in UI language
            
        Returns:
            Language name in English
        """
        return main_page.lang_mapping.get(translated_lang, translated_lang)
    
    def prepare_translation(
        self,
        blk_list: list[TextBlock],
        extra_context: str = "",
        *,
        requested_indices: Iterable[int] | None = None,
        project_glossary: list[dict[str, str]] | None = None,
    ) -> bool:
        """Resolve persistent hits and report whether local Gemma is still needed."""

        prepare = getattr(self.engine, "prepare_translation", None)
        if self._local_gemma_runtime_manager is None or not callable(prepare):
            return False
        glossary = (
            self.project_glossary
            if project_glossary is None
            else normalize_project_glossary(project_glossary)
        )
        prepare_kwargs = (
            {"project_glossary": glossary}
            if glossary or (project_glossary is not None and self.project_glossary)
            else {}
        )
        return bool(
            prepare(
                blk_list,
                extra_context,
                requested_indices=requested_indices,
                **prepare_kwargs,
            )
        )

    @property
    def translation_cache_status(self) -> str:
        return str(
            getattr(self.engine, "translation_cache_status", "refreshed")
            or "refreshed"
        )

    @property
    def uses_persistent_translation_memory(self) -> bool:
        return self._local_gemma_runtime_manager is not None

    def translation_cache_identity_for_blocks(
        self,
        blk_list: list[TextBlock],
        prepared_request: tuple[str, tuple[int, ...], str] | None = None,
        project_glossary: list[dict[str, str]] | None = None,
    ):
        identity = getattr(self, "translation_cache_identity", None)
        if not self.is_llm_engine:
            return identity
        if prepared_request is None:
            prepared_request = self.engine._prepare_translation_input_request(
                blk_list,
                include_blank=False,
            )
        request_scope = hashlib.sha256(prepared_request[0].encode("utf-8")).hexdigest()
        glossary = (
            getattr(self, "project_glossary", [])
            if project_glossary is None
            else normalize_project_glossary(project_glossary)
        )
        if glossary:
            return identity, request_scope, project_glossary_sha256(glossary)
        return identity, request_scope

    def translate_with_cache_manager(
        self,
        blk_list: list[TextBlock],
        image: np.ndarray,
        extra_context: str,
        cache_manager,
        *,
        project_glossary: list[dict[str, str]] | None = None,
    ) -> tuple[list[TextBlock], str]:
        """Translate a full block list while preserving the legacy non-Gemma cache."""

        glossary_kwargs = (
            {"project_glossary": project_glossary}
            if project_glossary
            or (
                project_glossary is not None
                and getattr(self, "project_glossary", [])
            )
            else {}
        )
        if self.uses_persistent_translation_memory or cache_manager is None:
            translated = self.translate(
                blk_list,
                image,
                extra_context,
                **glossary_kwargs,
            )
            return translated, self.translation_cache_status

        prepared_request = None
        if self.is_llm_engine:
            prepared_request = self.engine._prepare_translation_input_request(
                blk_list,
                include_blank=False,
            )
            requested_blocks = [blk_list[idx] for idx in prepared_request[1]]
        else:
            requested_blocks = [
                block
                for block in blk_list
                if str(getattr(block, "text", "") or "").strip()
            ]
        if not requested_blocks:
            return blk_list, self.translation_cache_status

        cache_key = cache_manager._get_translation_cache_key(
            image,
            self.source_lang_en,
            self.target_lang_en,
            self.translator_key,
            extra_context,
            self.translation_cache_identity_for_blocks(
                blk_list,
                prepared_request,
                project_glossary,
            ),
        )
        if cache_manager._can_serve_all_blocks_from_translation_cache(
            cache_key,
            requested_blocks,
        ):
            cache_manager._apply_cached_translations_to_blocks(
                cache_key,
                requested_blocks,
            )
            return blk_list, "hit"

        if prepared_request is None:
            translated = self.translate(
                blk_list,
                image,
                extra_context,
                **glossary_kwargs,
            )
        else:
            translated = self.translate(
                blk_list,
                image,
                extra_context,
                _prepared_translation_request=prepared_request,
                **glossary_kwargs,
            )
        # Keep the legacy cache useful for remote/traditional translators, but
        # store the raw translation before user dictionary substitution so both
        # hit and miss paths apply current rules exactly once.
        cache_manager._cache_translation_results(cache_key, requested_blocks)
        return translated, "refreshed"

    def _report_translation_memory_warning(self) -> None:
        store = getattr(self.main_page, "translation_memory_store", None)
        reason = (
            store.disabled_reason
            if isinstance(store, TranslationMemoryStore)
            else ""
        )
        if not reason:
            return
        warned_reasons = getattr(
            self.main_page,
            "_translation_memory_warned_reasons",
            None,
        )
        if not isinstance(warned_reasons, set):
            warned_reasons = set()
            self.main_page._translation_memory_warned_reasons = warned_reasons
        if reason in warned_reasons:
            return
        warned_reasons.add(reason)
        callback = getattr(self.main_page, "report_runtime_progress", None)
        if callable(callback):
            try:
                callback(
                    {
                        "phase": "translation",
                        "service": "gemma",
                        "status": "warning",
                        "step_key": "translation_memory",
                        "stage_name": "translation",
                        "message": QCoreApplication.translate(
                            "Translator",
                            "Persistent translation cache is unavailable, so caching is disabled for this task while normal translation continues.",
                        ),
                        "detail": reason,
                        "translation_memory_disabled": True,
                    }
                )
            except Exception:
                logger.warning(
                    "Unable to report the translation-memory fail-open warning.",
                    exc_info=True,
                )

    def translate(
        self,
        blk_list: list[TextBlock],
        image: np.ndarray = None,
        extra_context: str = "",
        *,
        requested_indices: Iterable[int] | None = None,
        _prepared_translation_request: tuple[str, tuple[int, ...], str] | None = None,
        project_glossary: list[dict[str, str]] | None = None,
    ) -> list[TextBlock]:
        """
        Translate text in text blocks using the configured translation engine.
        
        Args:
            blk_list: List of TextBlock objects to translate
            image: Image as numpy array (for context in LLM translators)
            extra_context: Additional context information for translation
            
        Returns:
            List of updated TextBlock objects with translations
        """
        llm_settings = self.settings.get_llm_settings()
        gpu_enabled = bool(self.settings.is_gpu_enabled())
        logger.info(
            "translation self-check: translator=%s ocr=%s gpu=%s resolved_device=%s image_input_enabled=%s blocks=%d extra_context_len=%d llm_engine=%s",
            self.translator_key,
            self.settings.get_tool_selection('ocr'),
            gpu_enabled,
            resolve_device(gpu_enabled),
            bool(llm_settings.get('image_input_enabled', False)),
            len(blk_list or []),
            len(extra_context or ""),
            self.is_llm_engine,
        )

        if self.is_llm_engine:
            glossary = (
                getattr(self, "project_glossary", [])
                if project_glossary is None
                else normalize_project_glossary(project_glossary)
            )
            glossary_kwargs = (
                {"project_glossary": glossary} if glossary else {}
            )
            # LLM translators need image and extra context
            if self._local_gemma_runtime_manager is not None:
                try:
                    return self.engine.translate(
                        blk_list,
                        image,
                        extra_context,
                        requested_indices=requested_indices,
                        **glossary_kwargs,
                    )
                finally:
                    self._report_translation_memory_warning()
            requested_blocks = blk_list
            if requested_indices is not None:
                requested = sorted({int(index) for index in requested_indices})
                invalid = [
                    index
                    for index in requested
                    if index < 0 or index >= len(blk_list)
                ]
                if invalid:
                    raise IndexError(
                        f"Requested translation block indices are out of range: {invalid}"
                    )
                requested_blocks = [blk_list[index] for index in requested]
            if _prepared_translation_request is None:
                return self.engine.translate(
                    requested_blocks,
                    image,
                    extra_context,
                    **glossary_kwargs,
                )
            return self.engine.translate(
                requested_blocks,
                image,
                extra_context,
                prepared_translation_request=_prepared_translation_request,
                **glossary_kwargs,
            )
        else:
            # Text-based translators only need the text blocks
            return self.engine.translate(blk_list)
