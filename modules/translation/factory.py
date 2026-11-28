import json
import hashlib

from .base import TranslationEngine
from .microsoft import MicrosoftTranslation
from .deepl import DeepLTranslation
from .yandex import YandexTranslation
from .llm.gpt import GPTTranslation
from .llm.claude import ClaudeTranslation
from .llm.gemini import GeminiTranslation
from .llm.deepseek import DeepseekTranslation
from .llm.custom_service import CustomServiceTranslation
from .llm.custom_local_gemma import CustomLocalGemmaTranslation


class TranslationFactory:
    """Factory for creating appropriate translation engines based on settings."""
    
    _engines = {}  # Cache of created engines
    
    # Map traditional translation services to their engine classes
    TRADITIONAL_ENGINES = {
        "Microsoft Translator": MicrosoftTranslation,
        "DeepL": DeepLTranslation,
        "Yandex": YandexTranslation
    }
    
    # Map LLM identifiers to their engine classes
    LLM_ENGINES = {
        "GPT-4.1": GPTTranslation,
        "GPT-4.1-mini": GPTTranslation,
        "Claude-4.6-Sonnet": ClaudeTranslation,
        "Claude-4.5-Haiku": ClaudeTranslation,
        "Gemini-2.5-Pro": GeminiTranslation,
        "Gemini-3.0-Flash": GeminiTranslation,
        "Deepseek-v3": DeepseekTranslation,
        "Custom Service": CustomServiceTranslation,
        "Custom Local Server(Gemma)": CustomLocalGemmaTranslation,
    }
    
    DEFAULT_LLM_ENGINE = GPTTranslation
    
    @classmethod
    def create_engine(
        cls,
        settings,
        source_lang: str,
        target_lang: str,
        translator_key: str,
        *,
        cache_scope: str | None = None,
    ) -> TranslationEngine:
        """
        Create or retrieve an appropriate translation engine based on settings.
        
        Args:
            settings: Settings object with translation configuration
            source_lang: Source language name
            target_lang: Target language name
            translator_key: Key identifying which translator to use
            
        Returns:
            Appropriate translation engine instance
        """
        # Create a cache key based on translator and language pair
        cache_key = cls._create_cache_key(translator_key, source_lang, target_lang, settings)
        storage_key = cache_key
        if cache_scope:
            storage_key = f"stage-batch:{cache_scope}:{cache_key}"
        
        # Return cached engine if available
        if storage_key in cls._engines:
            return cls._engines[storage_key]
        
        # Determine engine class and create engine
        engine_class = cls._get_engine_class(translator_key)
        engine = engine_class()
        
        # Initialize with appropriate parameters
        if translator_key not in cls.TRADITIONAL_ENGINES:
            engine.initialize(settings, source_lang, target_lang, translator_key)
        else:
            engine.initialize(settings, source_lang, target_lang)
        
        # Cache the engine
        engine._factory_cache_key = cache_key
        cls._engines[storage_key] = engine
        return engine

    @classmethod
    def release_cache_scope(cls, cache_scope: str) -> None:
        prefix = f"stage-batch:{cache_scope}:"
        for key in [key for key in cls._engines if key.startswith(prefix)]:
            del cls._engines[key]
    

    @classmethod
    def _get_engine_class(cls, translator_key: str):
        """Get the appropriate engine class based on translator key."""

        # First check if it's a traditional translation engine (exact match)
        if translator_key in cls.TRADITIONAL_ENGINES:
            return cls.TRADITIONAL_ENGINES[translator_key]
        
        if translator_key in cls.LLM_ENGINES:
            return cls.LLM_ENGINES[translator_key]

        # Default to LLM engine if no match found
        return cls.DEFAULT_LLM_ENGINE
    
    @classmethod
    def _create_cache_key(cls, translator_key: str,
                        source_lang: str,
                        target_lang: str,
                        settings) -> str:
        """
        Build a cache key for all translation engines.

        - Always includes per-translator credentials (if available),
          so changing any API key, URL, region, etc. triggers a new engine.
        - For LLM engines, also includes all LLM-specific settings
          (temperature, top_p, context, etc.).
        - The cache key is a hash of these dynamic values, combined with
          the translator key and language pair.
        - If no dynamic values are found, falls back to a simple key
          based on translator and language pair.
        """
        base = f"{translator_key}_{source_lang}_{target_lang}"

        # Gather any dynamic bits we care about:
        extras = {}

        # Always grab credentials for this service (if any)
        creds = settings.get_credentials(translator_key)
        if creds:
            extras["credentials"] = creds

        # If it's an LLM, also grab the llm settings
        is_llm = translator_key in cls.LLM_ENGINES
        if is_llm:
            extras["llm"] = settings.get_llm_settings()
            ocr_getter = getattr(settings, "get_tool_selection", None)
            if callable(ocr_getter):
                extras["ocr"] = ocr_getter("ocr")
        if translator_key == "Custom Local Server(Gemma)":
            extras["gemma_local_server"] = settings.get_gemma_local_server_settings()

        if not extras:
            return base

        # Otherwise, hash the combined extras dict
        extras_json = json.dumps(
            extras,
            sort_keys=True,
            separators=(",", ":"),
            default=str
        )
        digest = hashlib.sha256(extras_json.encode("utf-8")).hexdigest()

        # Append the fingerprint
        return f"{base}_{digest}"
