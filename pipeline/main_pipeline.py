from pipeline.cache_manager import CacheManager
from pipeline.block_detection import BlockDetectionHandler
from pipeline.inpainting import InpaintingHandler
from pipeline.ocr_handler import OCRHandler
from pipeline.translation_handler import TranslationHandler
from pipeline.segmentation_handler import SegmentationHandler
from pipeline.batch_processor import BatchProcessor
from pipeline.stage_batched_processor import StageBatchedProcessor
from pipeline.webtoon_batch import WebtoonBatchProcessor
from modules.ocr.local_runtime import LocalOCRRuntimeManager
from modules.ocr.selection import STAGE_BATCHED_WORKFLOW_MODE
from modules.translation.local_runtime import LocalGemmaRuntimeManager
from modules.utils.windows_installation import assert_selected_windows_models_installed
from PySide6.QtCore import QCoreApplication

class ComicTranslatePipeline:
    """Main pipeline orchestrator for comic translation."""
    
    def __init__(self, main_page):
        self.main_page = main_page
        
        # Initialize all components
        self.cache_manager = CacheManager()
        self.block_detection = BlockDetectionHandler(main_page)
        self.inpainting = InpaintingHandler(main_page)
        self.ocr_handler = OCRHandler(main_page, self.cache_manager, self)
        self.translation_handler = TranslationHandler(main_page, self.cache_manager, self)
        self.segmentation_handler = SegmentationHandler(main_page, self)
        
        # Pass shared handlers to the BatchProcessor to ensure state/cache is shared
        self.batch_processor = BatchProcessor(
            main_page, 
            self.cache_manager, 
            self.block_detection, 
            self.inpainting, 
            self.ocr_handler
        )
        self.stage_batched_processor = StageBatchedProcessor(
            main_page,
            self.cache_manager,
            self.block_detection,
            self.inpainting,
            self.ocr_handler,
        )
        
        # Pass shared handlers to the WebtoonBatchProcessor
        self.webtoon_batch_processor = WebtoonBatchProcessor(
            main_page,
            self.cache_manager,
            self.block_detection,
            self.inpainting,
            self.ocr_handler
        )

    def release_model_caches(self, *, raise_on_failure: bool = False) -> None:
        """Best-effort release of cached model engines/sessions to reduce RSS.

        This trades some responsiveness for lower memory after batch runs.
        """
        failures: list[Exception] = []
        # Drop handler-level caches
        try:
            self.block_detection.block_detector_cache = None
        except Exception as exc:
            failures.append(exc)
            pass
        try:
            self.inpainting.inpainter_cache = None
            self.inpainting.cached_inpainter_key = None
        except Exception as exc:
            failures.append(exc)
            pass

        # Drop factory-level engine caches (these often hold ONNX sessions)
        try:
            from modules.detection.factory import DetectionEngineFactory
            DetectionEngineFactory._engines.clear()
        except Exception as exc:
            failures.append(exc)
            pass
        try:
            from modules.ocr.factory import OCRFactory
            OCRFactory._engines.clear()
        except Exception as exc:
            failures.append(exc)
            pass
        try:
            from modules.translation.factory import TranslationFactory
            TranslationFactory._engines.clear()
        except Exception as exc:
            failures.append(exc)
            pass

        # Encourage Python-side cleanup; native allocators may still keep arenas.
        try:
            import gc
            gc.collect()
        except Exception as exc:
            failures.append(exc)
            pass
        if raise_on_failure and failures:
            raise failures[0]

    # Block detection methods (delegate to block_detection)
    def load_box_coords(self, blk_list):
        """Load bounding box coordinates."""
        self.block_detection.load_box_coords(blk_list)

    def detect_blocks(self, load_rects=True):
        """Detect text blocks in the image."""
        return self.block_detection.detect_blocks(load_rects)

    def on_blk_detect_complete(self, result):
        """Handle completion of block detection."""
        self.block_detection.on_blk_detect_complete(result)

    # Inpainting methods (delegate to inpainting)
    def manual_inpaint(self):
        """Perform manual inpainting."""
        return self.inpainting.manual_inpaint()

    def inpaint_complete(self, patch_list):
        """Handle completion of inpainting."""
        self.inpainting.inpaint_complete(patch_list)

    def get_inpainted_patches(self, mask, inpainted_image):
        """Get inpainted patches from mask and image."""
        return self.inpainting.get_inpainted_patches(mask, inpainted_image)

    def inpaint(self):
        """Perform inpainting and return patches."""
        return self.inpainting.inpaint()

    def get_selected_block(self):
        """Get the currently selected text block."""
        rect = self.main_page.image_viewer.selected_rect
        if not rect:
            return None
        srect = rect.mapRectToScene(rect.rect())
        srect_coords = srect.getCoords()
        blk = self.main_page.rect_item_ctrl.find_corresponding_text_block(srect_coords)
        return blk

    # OCR methods (delegate to ocr_handler)
    def OCR_image(self, single_block=False):
        """Perform OCR on image or single block."""
        self.ocr_handler.OCR_image(single_block)

    def OCR_webtoon_visible_area(self, single_block=False):
        """Perform OCR on visible area in webtoon mode."""
        self.ocr_handler.OCR_webtoon_visible_area(single_block)

    # Translation methods (delegate to translation_handler)
    def translate_image(self, single_block=False):
        """Translate image or single block."""
        self.translation_handler.translate_image(single_block)

    def translate_webtoon_visible_area(self, single_block=False):
        """Translate visible area in webtoon mode."""
        self.translation_handler.translate_webtoon_visible_area(single_block)
    
    # Batch processing methods
    def batch_process(
        self,
        selected_paths=None,
        *,
        execution_settings=None,
        run_lock_token=None,
    ):
        """Regular batch processing."""
        stage_processor = getattr(self, "stage_batched_processor", None)
        if isinstance(stage_processor, StageBatchedProcessor):
            run_lock = getattr(stage_processor, "_stage_run_lock", None)
            active_token = getattr(stage_processor, "_stage_run_lock_token", None)
            if (
                run_lock is not None
                and run_lock.locked()
                and active_token is not run_lock_token
            ):
                raise RuntimeError(
                    QCoreApplication.translate(
                        "StageBatchedProcessor",
                        "A Stage-Batched run is already active.",
                    )
                )
        paths = list(selected_paths or self.main_page.image_files or [])
        settings_page = (
            execution_settings.settings_page
            if execution_settings is not None
            else self.main_page.settings_page
        )
        workflow_mode = settings_page.get_workflow_mode()
        if workflow_mode == STAGE_BATCHED_WORKFLOW_MODE:
            if execution_settings is None and run_lock_token is None:
                return self.stage_batched_processor.batch_process(paths)
            return self.stage_batched_processor.batch_process(
                paths,
                execution_settings=execution_settings,
                run_lock_token=run_lock_token,
            )
        source_lang = self.main_page.s_combo.currentText()
        source_lang_english = self.main_page.lang_mapping.get(source_lang, source_lang)
        assert_selected_windows_models_installed(
            self.main_page.settings_page,
            source_lang_english,
        )
        try:
            return self.batch_processor.batch_process(paths)
        finally:
            self._stop_page_batch_runtimes()
    
    def webtoon_batch_process(self, selected_paths=None):
        """Webtoon batch processing with seam-aware virtual-page streaming."""
        source_lang = self.main_page.s_combo.currentText()
        assert_selected_windows_models_installed(
            self.main_page.settings_page,
            self.main_page.lang_mapping.get(source_lang, source_lang),
        )
        try:
            return self.webtoon_batch_processor.webtoon_batch_process(selected_paths)
        finally:
            self._stop_page_batch_runtimes()

    def _stop_page_batch_runtimes(self) -> None:
        gemma = getattr(self.main_page, "local_translation_runtime_manager", None)
        ocr = getattr(self.main_page, "local_ocr_runtime_manager", None)
        try:
            if isinstance(gemma, LocalGemmaRuntimeManager):
                gemma.shutdown(allow_foreign_owner_teardown=True)
        finally:
            if isinstance(ocr, LocalOCRRuntimeManager):
                ocr.shutdown(allow_foreign_owner_teardown=True)

    # Segmentation methods (delegate to segmentation_handler)
    def segment_webtoon_visible_area(self):
        """Perform segmentation on visible area in webtoon mode."""
        return self.segmentation_handler.segment_webtoon_visible_area()
