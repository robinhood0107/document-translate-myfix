import json
import hashlib

from modules.utils.device import resolve_device, torch_available
from .base import OCREngine
from .selection import normalize_ocr_mode
from .microsoft_ocr import MicrosoftOCR
from .google_ocr import GoogleOCR
from .gpt_ocr import GPTOCR
from .hunyuan_ocr import HunyuanOCREngine
from .mangalmm_full_page.engine import MangaLMMOCREngine
from .paddle_crop.engine import PaddleOCRVLEngine
from .paddle_spotting.engine import PaddleOCRVLSpottingEngine
from .ppocr import PPOCRv5Engine
from .manga_ocr.onnx_engine import MangaOCREngineONNX
from .pororo.onnx_engine import PororoOCREngineONNX  
from .gemini_ocr import GeminiOCR
from .mit48_engine import Mit48OCREngine
from .mit48_assets import (
    MIT48_AR_MODEL_IDENTITY,
    MIT48_CTC_MODEL_IDENTITY,
    MIT48_RUNTIME_IDENTITY,
)


class OCRFactory:
    """Factory for creating appropriate OCR engines based on settings."""
    
    _engines = {}  # Cache of created engines

    LLM_ENGINE_IDENTIFIERS = {
        "GPT": GPTOCR,
        "Gemini": GeminiOCR,
    }
    
    @classmethod
    def create_engine(
        cls, 
        settings, 
        source_lang_english: str, 
        ocr_model: str, 
        backend: str = 'onnx',
        selected_ocr_mode: str | None = None,
        cache_scope: str | None = None,
    ) -> OCREngine:
        """
        Create or retrieve an appropriate OCR engine based on settings.
        
        Args:
            settings: Settings object with OCR configuration
            source_lang_english: Source language in English
            ocr_model: OCR model to use
            backend: Backend to use ('onnx' or 'torch')
            
        Returns:
            Appropriate OCR engine instance
        """
        # build cache key
        cache_key = cls._create_cache_key(
            ocr_model, 
            source_lang_english, 
            settings, 
            backend,
            selected_ocr_mode=selected_ocr_mode,
        )
        storage_key = cache_key
        if cache_scope:
            storage_key = f"stage-batch:{cache_scope}:{cache_key}"

        # 1) if we already made it, return it
        if storage_key in cls._engines:
            return cls._engines[storage_key]

        # 2) Create the direct/local engine selected in settings.
        engine = cls._create_new_engine(
            settings,
            source_lang_english,
            ocr_model,
            backend,
            selected_ocr_mode=selected_ocr_mode,
        )
        cls._engines[storage_key] = engine
        return engine

    @classmethod
    def release_cache_scope(cls, cache_scope: str) -> None:
        prefix = f"stage-batch:{cache_scope}:"
        for key in [key for key in cls._engines if key.startswith(prefix)]:
            del cls._engines[key]
    
    @classmethod
    def _create_cache_key(
        cls, 
        ocr_key: str,
        source_lang: str,
        settings, 
        backend: str = 'onnx',
        *,
        selected_ocr_mode: str | None = None,
    ) -> str:
        """
        Build a cache key for all ocr engines.

        - Always includes per-ocr credentials (if available),
          so changing any API key, URL, region, etc. triggers a new engine.
        - For LLM engines, also includes all LLM-specific settings
          (temperature, top_p, context, etc.).
        - The cache key is a hash of these dynamic values, combined with
          the ocr key and source language.
        - If no dynamic values are found, falls back to a simple key
          based on ocr and source language.
        """
        is_mit48 = ocr_key in {"MIT 48px AR", "MIT 48px CTC"}
        cache_backend = "torch" if is_mit48 else backend
        base = f"{ocr_key}_{source_lang}_{cache_backend}"

        # Gather any dynamic bits we care about:
        extras = {}

        creds = settings.get_credentials(ocr_key)
        device = resolve_device(
            settings.is_gpu_enabled(),
            "torch" if is_mit48 else backend,
        )

        if creds:
            extras["credentials"] = creds
        if device:
            extras["device"] = device
        if hasattr(settings, "get_ocr_generic_settings"):
            generic_settings = settings.get_ocr_generic_settings()
            if isinstance(generic_settings, dict) and generic_settings:
                extras["ocr_generic"] = generic_settings
        if ocr_key == "PaddleOCR VL":
            extras["paddleocr_vl"] = settings.get_paddleocr_vl_settings()
        if ocr_key == "PaddleOCR VL Spotting":
            extras["paddleocr_vl_spotting"] = (
                settings.get_paddleocr_vl_spotting_settings()
            )
        if ocr_key == "HunyuanOCR":
            extras["hunyuan_ocr"] = settings.get_hunyuan_ocr_settings()
        if ocr_key == "MangaLMM":
            extras["mangalmm_ocr"] = settings.get_mangalmm_ocr_settings()
            extras["selected_ocr_mode"] = normalize_ocr_mode(selected_ocr_mode)
        if is_mit48:
            extras["mit48_identity"] = {
                "model": (
                    MIT48_AR_MODEL_IDENTITY
                    if ocr_key == "MIT 48px AR"
                    else MIT48_CTC_MODEL_IDENTITY
                ),
                "runtime": MIT48_RUNTIME_IDENTITY,
            }

        # The LLM OCR engines currently don't use the settings in the LLMs tab
        # so exclude this for now

        # # If it's an LLM, also grab the llm settings
        # is_llm = any(identifier in ocr_key
        #              for identifier in cls.LLM_ENGINE_IDENTIFIERS)
        # if is_llm:
        #     extras["llm"] = settings.get_llm_settings()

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
    
    @classmethod
    def _create_new_engine(
        cls, 
        settings, 
        source_lang_english: str, 
        ocr_model: str, 
        backend: str = 'onnx',
        *,
        selected_ocr_mode: str | None = None,
    ) -> OCREngine:
        """Create a new OCR engine instance based on model and language."""
        
        # Model-specific factory functions
        general = {
            'Microsoft OCR': cls._create_microsoft_ocr,
            'Google Cloud Vision': cls._create_google_ocr,
            'GPT-4.1-mini': lambda s: cls._create_gpt_ocr(s, ocr_model),
            'Gemini-2.0-Flash': lambda s: cls._create_gemini_ocr(s, ocr_model),
            'PaddleOCR VL': cls._create_paddleocr_vl,
            'PaddleOCR VL Spotting': cls._create_paddleocr_vl_spotting,
            'HunyuanOCR': cls._create_hunyuan_ocr,
            'MangaLMM': lambda s: cls._create_mangalmm_ocr(
                s,
                source_lang_english=source_lang_english,
                selected_ocr_mode=selected_ocr_mode,
            ),
            'MIT 48px AR': lambda s: cls._create_mit48_ocr(
                s,
                "ar",
                source_lang_english,
            ),
            'MIT 48px CTC': lambda s: cls._create_mit48_ocr(
                s,
                "ctc",
                source_lang_english,
            ),
        }
        
        # Language-specific factory functions (for Default model)
        language_factories = {
            'Japanese': lambda s: cls._create_manga_ocr(s, backend),
            'Korean': lambda s: cls._create_pororo_ocr(s, backend),
            'Chinese': lambda s: cls._create_ppocr(s, 'ch', backend),
            'Russian': lambda s: cls._create_ppocr(s, 'ru', backend),
            'French': lambda s: cls._create_ppocr(s, 'latin', backend),
            'English': lambda s: cls._create_ppocr(s, 'en', backend),
            'Spanish': lambda s: cls._create_ppocr(s, 'latin', backend),
            'Italian': lambda s: cls._create_ppocr(s, 'latin', backend),
            'German': lambda s: cls._create_ppocr(s, 'latin', backend),
            'Dutch': lambda s: cls._create_ppocr(s, 'latin', backend),
        }
        
        # Check if we have a specific model factory
        if ocr_model in general:
            return general[ocr_model](settings)
        
        # For Default, use language-specific engines
        if ocr_model == 'Default' and source_lang_english in language_factories:
            return language_factories[source_lang_english](settings)
        
        return 
    
    @staticmethod
    def _create_microsoft_ocr(settings) -> OCREngine:
        credentials = settings.get_credentials(settings.ui.tr("Microsoft Azure"))
        engine = MicrosoftOCR()
        engine.initialize(
            api_key=credentials['api_key_ocr'],
            endpoint=credentials['endpoint']
        )
        return engine
    
    @staticmethod
    def _create_google_ocr(settings) -> OCREngine:
        credentials = settings.get_credentials(settings.ui.tr("Google Cloud"))
        engine = GoogleOCR()
        engine.initialize(api_key=credentials['api_key'])
        return engine
    
    @staticmethod
    def _create_gpt_ocr(settings, model) -> OCREngine:
        credentials = settings.get_credentials(settings.ui.tr("Open AI GPT"))
        api_key = credentials.get('api_key', '')
        engine = GPTOCR()
        engine.initialize(api_key=api_key, model=model)
        return engine
    
    @staticmethod
    def _create_manga_ocr(settings, backend: str = 'onnx') -> OCREngine:
        device = resolve_device(settings.is_gpu_enabled(), backend)
        generic = settings.get_ocr_generic_settings() if hasattr(settings, "get_ocr_generic_settings") else {}
        expansion_percentage = int(generic.get("manga_expansion_percentage", 7))
        
        if backend.lower() == 'torch' and torch_available():
            from .manga_ocr.engine import MangaOCREngine
            engine = MangaOCREngine()
            engine.initialize(device=device, expansion_percentage=expansion_percentage)
        else:
            engine = MangaOCREngineONNX()
            engine.initialize(device=device, expansion_percentage=expansion_percentage)
        
        return engine
    
    @staticmethod
    def _create_pororo_ocr(settings, backend: str = 'onnx') -> OCREngine:
        device = resolve_device(settings.is_gpu_enabled(), backend)
        
        if backend.lower() == 'torch' and torch_available():
            from .pororo.engine import PororoOCREngine
            engine = PororoOCREngine()
            engine.initialize(device=device)
        else:
            engine = PororoOCREngineONNX()
            engine.initialize(device=device)
        
        return engine
    
    @staticmethod
    def _create_ppocr(settings, lang: str, backend: str = 'onnx') -> OCREngine:
        device = resolve_device(settings.is_gpu_enabled(), backend)
        if backend.lower() == 'torch' and torch_available():
            from .ppocr.torch.engine import PPOCRv5TorchEngine
            device = resolve_device(settings.is_gpu_enabled(), 'torch')
            engine = PPOCRv5TorchEngine()
            engine.initialize(lang=lang, device=device)
        else:
            engine = PPOCRv5Engine()
            engine.initialize(lang=lang, device=device)
        
        return engine
    
    @staticmethod
    def _create_gemini_ocr(settings, model) -> OCREngine:
        engine = GeminiOCR()
        engine.initialize(settings, model)
        return engine

    @staticmethod
    def _create_paddleocr_vl(settings) -> OCREngine:
        engine = PaddleOCRVLEngine()
        engine.initialize(settings)
        return engine

    @staticmethod
    def _create_paddleocr_vl_spotting(settings) -> OCREngine:
        engine = PaddleOCRVLSpottingEngine()
        engine.initialize(settings)
        return engine

    @staticmethod
    def _create_hunyuan_ocr(settings) -> OCREngine:
        engine = HunyuanOCREngine()
        engine.initialize(settings)
        return engine

    @staticmethod
    def _create_mangalmm_ocr(
        settings,
        *,
        source_lang_english: str,
        selected_ocr_mode: str | None,
    ) -> OCREngine:
        engine = MangaLMMOCREngine()
        engine.initialize(
            settings,
            source_lang_english=source_lang_english,
            selected_ocr_mode=selected_ocr_mode,
        )
        return engine

    @staticmethod
    def _create_mit48_ocr(
        settings,
        variant: str,
        source_lang_english: str,
    ) -> OCREngine:
        use_gpu = settings.is_gpu_enabled()
        device = resolve_device(use_gpu, "torch")
        if use_gpu and device == "cpu":
            raise RuntimeError(
                "MIT 48px GPU inference was selected, but no PyTorch GPU device is available."
            )
        engine = Mit48OCREngine(variant, device, source_lang_english)
        engine.initialize()
        return engine
