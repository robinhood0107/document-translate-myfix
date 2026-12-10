from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import hashlib
import os
import tempfile
import tracemalloc
import unittest
from unittest import mock

import numpy as np

from app.projects.checkpoint_store import (
    ProjectCheckpointStore,
    checkpoint_reference_for_save,
)
from app.projects.project_types import PROJECT_KIND_SERIES, PROJECT_KIND_SINGLE
from app.projects.stage_checkpoints import (
    DETECTION_RENDER_AREA_SCHEMA_VERSION,
    RenderCheckpointResult,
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
    invalidate_project_page_checkpoints,
    lookup_inpaint_checkpoint,
    lookup_detection_checkpoint,
    lookup_ocr_checkpoint,
    lookup_render_checkpoint,
    lookup_translation_checkpoint,
    materialize_render_checkpoint_output,
    open_project_stage_checkpoint_store,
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
from modules.ocr.persistent_cache import snapshot_raw_ocr_result
from modules.utils.ocr_debug import (
    HUNYUAN_OCR_RESPONSE_CONTRACT_VERSION,
    OCR_EMPTY_REASON_HUNYUAN_TRUNCATED,
    PADDLE_SPOTTING_OCR_RESPONSE_CONTRACT_VERSION,
)
from modules.utils.download import ModelDownloader, ModelID, ModelSpec
from modules.utils.exceptions import OperationCancelledError
from modules.utils.textblock import TextBlock


class ProjectStageCheckpointTests(unittest.TestCase):
    def test_detection_identity_uses_render_geometry_schema_v2(self) -> None:
        self.assertEqual(
            DETECTION_RENDER_AREA_SCHEMA_VERSION,
            "detected-bubble-render-area-v2",
        )

    def test_font_identity_uses_exact_custom_file_sha(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            font_path = Path(temporary) / "custom-font.ttf"
            font_path.write_bytes(b"stable-custom-font")
            main_page = SimpleNamespace(
                _custom_font_path_to_family={
                    str(font_path): "Custom Family"
                }
            )
            with mock.patch(
                "app.projects.stage_checkpoints."
                "_stable_system_font_identity",
                side_effect=AssertionError(
                    "An exact custom font must not use system fallback."
                ),
            ):
                identity = resolve_font_identity(
                    main_page,
                    "Custom Family",
                )
            self.assertEqual(identity["family"], "Custom Family")
            self.assertEqual(identity["file_name"], font_path.name)
            self.assertEqual(
                identity["file_sha256"],
                hashlib.sha256(b"stable-custom-font").hexdigest(),
            )

    def test_system_font_identity_returns_a_defensive_copy(self) -> None:
        stable = {
            "family": "Sans Serif",
            "resolved_family": "Stable Sans",
            "fallback_family": "Stable Fallback",
            "file_name": "",
            "file_sha256": "",
            "program_sha256": "1" * 64,
            "fallback_program_sha256": "2" * 64,
            "font_catalog_sha256": "3" * 64,
            "qt_version": "6.test",
            "platform": {"system": "test"},
        }
        with mock.patch(
            "app.projects.stage_checkpoints."
            "_stable_system_font_identity",
            return_value=stable,
        ):
            first = resolve_font_identity(
                SimpleNamespace(_custom_font_path_to_family={}),
                "Sans Serif",
            )
            first["platform"]["system"] = "mutated"
            second = resolve_font_identity(
                SimpleNamespace(_custom_font_path_to_family={}),
                "Sans Serif",
            )
        self.assertEqual(second, stable)

    def _store(
        self,
        root: str,
    ) -> tuple[Path, object, ProjectCheckpointStore]:
        project_file = Path(root) / "chapter01.ctpr"
        project_file.write_bytes(b"project")
        reference = checkpoint_reference_for_save(None, project_file)
        store = ProjectCheckpointStore(
            project_file,
            reference,
            enabled=True,
        )
        self.assertTrue(store.ensure_initialized())
        return project_file, reference, store

    @staticmethod
    def _blocks() -> list[TextBlock]:
        first = TextBlock(
            text_bbox=np.array([10, 20, 110, 160], dtype=np.int32),
            bubble_bbox=np.array([5, 10, 120, 175], dtype=np.int32),
            text_class="text_bubble",
            block_id="block-a",
            direction="vertical",
            font_color=(0, 0, 0),
            detector_origin="direct_text",
            detector_text_bbox=np.array(
                [10, 20, 110, 160], dtype=np.int32
            ),
            detector_provider="RTDetrV2ONNXDetection",
        )
        first._render_original_xyxy = [10, 20, 110, 160]
        first._render_area_source = "detected_bubble"
        first._render_area_xyxy = [5, 10, 120, 175]
        second = TextBlock(
            text_bbox=np.array([200, 30, 280, 90], dtype=np.int32),
            text_class="text_free",
            block_id="block-b",
            direction="horizontal",
            font_color=(255, 255, 255),
        )
        return [first, second]

    def test_decoded_content_hash_includes_dtype_shape_and_pixels(self) -> None:
        base = np.zeros((4, 5, 3), dtype=np.uint8)
        changed = base.copy()
        changed[0, 0, 0] = 1

        self.assertNotEqual(
            decoded_image_sha256(base),
            decoded_image_sha256(changed),
        )
        self.assertNotEqual(
            decoded_image_sha256(base),
            decoded_image_sha256(base.astype(np.uint16)),
        )
        self.assertNotEqual(
            decoded_image_sha256(base),
            decoded_image_sha256(np.zeros((5, 4, 3), dtype=np.uint8)),
        )

    def test_decoded_image_hash_preserves_checkpoint_bytes_for_strided_arrays(self) -> None:
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)

        self.assertEqual(
            decoded_image_sha256(image),
            "249ae46b60a53547614ac47df75a330b89031ab40c99d9aa4db9de0dac7a51af",
        )
        self.assertEqual(
            decoded_image_sha256(image[:, ::2, :]),
            "39f5f074fe8406afcf3dc9c0a8c35714ee4893d498c032a512dccaeded235720",
        )

    def test_decoded_image_hash_matches_legacy_bytes_without_duplicate_copy(self) -> None:
        arrays = [
            np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
            np.arange(60, dtype=np.int16).reshape(4, 5, 3)[::2, 1::2, :],
            np.arange(12, dtype=">u2").reshape(2, 2, 3),
            np.zeros((0, 3, 2), dtype=np.uint8),
            np.zeros((2, 0), dtype=np.int32),
        ]

        for image in arrays:
            contiguous = np.ascontiguousarray(image)
            expected = hashlib.sha256(
                str(contiguous.dtype).encode("ascii", errors="strict")
                + b"\0"
                + ",".join(str(int(item)) for item in contiguous.shape).encode(
                    "ascii",
                    errors="strict",
                )
                + b"\0"
                + contiguous.tobytes(order="C")
            ).hexdigest()
            self.assertEqual(decoded_image_sha256(image), expected)

        image = np.zeros((512, 1024, 3), dtype=np.uint8)
        strided = image[:, ::2, :]
        for candidate, max_peak in (
            (image, image.nbytes // 2),
            (strided, strided.nbytes * 3 // 2),
        ):
            tracemalloc.start()
            try:
                decoded_image_sha256(candidate)
                _current, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, max_peak)

    def test_detection_round_trip_preserves_order_class_and_mask(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            blocks = self._blocks()
            blocks[0].canonical_block_id = "block-a"
            blocks[0].duplicate_alias_block_ids = ["detector-alias-a"]
            blocks[0].compound_group_id = "compound-a"
            blocks[0].merge_split_diagnostics = {
                "source_units": [
                    {
                        "block_id": "source-a",
                        "image_path": "example_source_page.png",
                    }
                ]
            }
            identity = {"detector": "RT-DETR-v2", "runtime": "test"}
            source_sha = "1" * 64
            fingerprint = build_detection_fingerprint(
                source_sha256=source_sha,
                identity=identity,
            )
            mask = {
                "raw": np.arange(16, dtype=np.uint8).reshape(4, 4),
                "kind": "detector",
            }

            self.assertTrue(
                record_detection_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    source_sha256=source_sha,
                    identity=identity,
                    blocks=blocks,
                    precomputed_mask_details=mask,
                )
            )
            restored = lookup_detection_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                source_sha256=source_sha,
                identity=identity,
            )

            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(
                [block.block_id for block in restored.blocks],
                ["block-a", "block-b"],
            )
            self.assertEqual(
                [block.text_class for block in restored.blocks],
                ["text_bubble", "text_free"],
            )
            self.assertEqual(
                restored.blocks[0].duplicate_alias_block_ids,
                ["detector-alias-a"],
            )
            self.assertEqual(
                restored.blocks[0].canonical_block_id,
                "block-a",
            )
            self.assertEqual(
                restored.blocks[0].compound_group_id,
                "compound-a",
            )
            self.assertEqual(
                restored.blocks[0].merge_split_diagnostics["source_units"],
                [
                    {
                        "block_id": "source-a",
                        "image_path": "example_source_page.png",
                    }
                ],
            )
            self.assertEqual(
                detection_structure_signature(restored.blocks),
                detection_structure_signature(blocks),
            )
            self.assertEqual(
                restored.blocks[0]._render_original_xyxy,
                blocks[0]._render_original_xyxy,
            )
            self.assertEqual(
                restored.blocks[0]._render_area_xyxy,
                blocks[0]._render_area_xyxy,
            )
            self.assertEqual(
                restored.blocks[0]._render_area_source,
                "detected_bubble",
            )
            self.assertEqual(
                restored.blocks[0].detector_origin,
                "direct_text",
            )
            np.testing.assert_array_equal(
                restored.blocks[0].detector_text_bbox,
                blocks[0].detector_text_bbox,
            )
            self.assertEqual(
                restored.blocks[0].detector_provider,
                "RTDetrV2ONNXDetection",
            )
            np.testing.assert_array_equal(
                restored.precomputed_mask_details["raw"],
                mask["raw"],
            )

    def test_detection_metadata_mismatch_is_a_cache_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            identity = {"detector": "RT-DETR-v2", "runtime": "test"}
            source_sha = "2" * 64
            fingerprint = build_detection_fingerprint(
                source_sha256=source_sha,
                identity=identity,
            )
            self.assertTrue(
                record_detection_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    source_sha256=source_sha,
                    identity=identity,
                    blocks=self._blocks(),
                    precomputed_mask_details=None,
                )
            )

            self.assertIsNone(
                lookup_detection_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    source_sha256="3" * 64,
                    identity=identity,
                )
            )

    def test_ocr_round_trip_restores_raw_results_and_retained_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            detection_blocks = self._blocks()
            detection_blocks[1].merge_split_diagnostics = {
                "source_units": [
                    {
                        "block_id": "source-b",
                        "image_path": "example_source_page.png",
                    }
                ]
            }
            detection_fingerprint = "4" * 64
            identity = build_project_ocr_identity(
                detection_fingerprint=detection_fingerprint,
                runtime_identity={"runtime_fingerprint": "official-image"},
                policy={
                    "primary_ocr_engine": "PaddleOCR VL",
                    "normalized_ocr_mode": "best_local",
                },
                paddle_settings={
                    "max_new_tokens": 512,
                    "prettify_markdown": False,
                    "visualize": False,
                },
                source_lang_english="Japanese",
            )
            fingerprint = build_project_ocr_fingerprint(identity)
            retained = [detection_blocks[1]]
            retained[0].text = "raw OCR"
            retained[0].texts = ["raw", "OCR"]
            retained[0].ocr_status = "ok"
            retained[0].ocr_raw_text = "raw OCR"
            raw_results = {
                retained[0].block_id: snapshot_raw_ocr_result(retained[0])
            }

            self.assertTrue(
                record_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=retained,
                    raw_results=raw_results,
                    attempt_count=2,
                    engine_name="PaddleOCRVLEngine",
                    page_profile={"diagnostic": {"status": "ok"}},
                )
            )
            fresh_detection_blocks = self._blocks()
            fresh_detection_blocks[1].merge_split_diagnostics = {
                "source_units": [
                    {
                        "block_id": "source-b",
                        "image_path": "example_source_page.png",
                    }
                ]
            }
            original_text = fresh_detection_blocks[1].text
            self.assertIsNone(
                lookup_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    detection_blocks=fresh_detection_blocks,
                    require_all_blocks=True,
                )
            )
            self.assertEqual(fresh_detection_blocks[1].text, original_text)
            restored = lookup_ocr_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                identity=identity,
                detection_blocks=fresh_detection_blocks,
            )

            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(
                [block.block_id for block in restored.blocks],
                ["block-b"],
            )
            self.assertEqual(restored.blocks[0].text, "raw OCR")
            self.assertEqual(restored.blocks[0].texts, ["raw", "OCR"])
            self.assertEqual(
                restored.blocks[0].merge_split_diagnostics["source_units"],
                [
                    {
                        "block_id": "source-b",
                        "image_path": "example_source_page.png",
                    }
                ],
            )
            self.assertEqual(restored.attempt_count, 2)
            self.assertEqual(
                restored.page_profile,
                {"diagnostic": {"status": "ok"}},
            )

    def test_dictionary_is_not_part_of_project_ocr_identity(self) -> None:
        common = {
            "detection_fingerprint": "5" * 64,
            "runtime_identity": {"runtime_fingerprint": "runtime"},
            "policy": {
                "primary_ocr_engine": "PaddleOCR VL",
                "normalized_ocr_mode": "best_local",
            },
            "paddle_settings": {
                "max_new_tokens": 512,
                "prettify_markdown": False,
                "visualize": False,
            },
            "source_lang_english": "Japanese",
        }
        first = build_project_ocr_identity(**common)
        second = build_project_ocr_identity(**common)

        self.assertEqual(first, second)
        self.assertNotIn("dictionary", first)

    def test_crop_ocr_identity_is_unchanged_by_spotting_only_settings(
        self,
    ) -> None:
        identity = build_project_ocr_identity(
            detection_fingerprint="6" * 64,
            runtime_identity={"runtime_fingerprint": "crop-runtime"},
            policy={
                "primary_ocr_engine": "PaddleOCR VL",
                "normalized_ocr_mode": "paddleocr_vl",
            },
            paddle_settings={
                "max_new_tokens": 512,
                "max_completion_tokens": 4096,
                "request_timeout_sec": 600,
                "prettify_markdown": False,
                "visualize": False,
            },
            source_lang_english="Japanese",
        )

        self.assertNotIn("max_completion_tokens", identity)
        self.assertNotIn("request_timeout_sec", identity)

    def test_hunyuan_ocr_identity_versions_its_response_contract(self) -> None:
        common = {
            "detection_fingerprint": "6" * 64,
            "runtime_identity": {"runtime_fingerprint": "hunyuan-runtime"},
            "policy": {
                "primary_ocr_engine": "HunyuanOCR",
                "normalized_ocr_mode": "best_local",
            },
            "paddle_settings": {},
            "source_lang_english": "Chinese",
        }
        identity = build_project_ocr_identity(**common)
        legacy_identity = dict(identity)
        legacy_identity.pop("ocr_response_contract_version")

        self.assertEqual(
            identity["ocr_response_contract_version"],
            HUNYUAN_OCR_RESPONSE_CONTRACT_VERSION,
        )
        self.assertNotEqual(
            build_project_ocr_fingerprint(identity),
            build_project_ocr_fingerprint(legacy_identity),
        )

    def test_truncated_hunyuan_result_is_not_recorded_as_project_checkpoint(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            block = self._blocks()[0]
            block.text = ""
            block.ocr_status = "empty_initial"
            block.ocr_empty_reason = OCR_EMPTY_REASON_HUNYUAN_TRUNCATED
            identity = build_project_ocr_identity(
                detection_fingerprint="7" * 64,
                runtime_identity={"runtime_fingerprint": "hunyuan-runtime"},
                policy={
                    "primary_ocr_engine": "HunyuanOCR",
                    "normalized_ocr_mode": "best_local",
                },
                paddle_settings={},
                source_lang_english="Chinese",
            )
            fingerprint = build_project_ocr_fingerprint(identity)

            self.assertFalse(
                record_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=[block],
                    raw_results={
                        block.block_id: snapshot_raw_ocr_result(block)
                    },
                    attempt_count=1,
                    engine_name="HunyuanOCREngine",
                    page_profile={},
                )
            )
            self.assertIsNone(
                lookup_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    detection_blocks=[self._blocks()[0]],
                )
            )

    def test_spotting_ocr_identity_includes_its_request_contract(
        self,
    ) -> None:
        identity = build_project_ocr_identity(
            detection_fingerprint="7" * 64,
            runtime_identity={"runtime_fingerprint": "spotting-runtime"},
            policy={
                "primary_ocr_engine": "PaddleOCR VL Spotting",
                "normalized_ocr_mode": "paddleocr_vl_spotting",
            },
            paddle_settings={
                "max_completion_tokens": 3000,
                "request_timeout_sec": 360,
            },
            source_lang_english="Japanese",
        )

        self.assertEqual(identity["max_completion_tokens"], 3000)
        self.assertEqual(identity["request_timeout_sec"], 360)
        self.assertEqual(
            identity["ocr_response_contract_version"],
            PADDLE_SPOTTING_OCR_RESPONSE_CONTRACT_VERSION,
        )

    def test_spotting_response_version_misses_old_checkpoint_and_hits_new(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            new_identity = build_project_ocr_identity(
                detection_fingerprint="8" * 64,
                runtime_identity={"runtime_fingerprint": "spotting-runtime"},
                policy={
                    "primary_ocr_engine": "PaddleOCR VL Spotting",
                    "normalized_ocr_mode": "paddleocr_vl_spotting",
                },
                paddle_settings={
                    "max_completion_tokens": 3000,
                    "request_timeout_sec": 360,
                },
                source_lang_english="Japanese",
            )
            old_identity = dict(new_identity)
            old_identity.pop("ocr_response_contract_version")
            old_fingerprint = build_project_ocr_fingerprint(old_identity)
            new_fingerprint = build_project_ocr_fingerprint(new_identity)
            partial_block = self._blocks()[0]
            partial_block.text = "partial"
            partial_block.texts = ["partial"]
            partial_block.ocr_status = "ok"
            partial_raw = {
                partial_block.block_id: snapshot_raw_ocr_result(partial_block)
            }

            self.assertTrue(
                record_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=old_fingerprint,
                    identity=old_identity,
                    blocks=[partial_block],
                    raw_results=partial_raw,
                    attempt_count=2,
                    engine_name="PaddleOCRVLSpottingEngine",
                    page_profile={"attempts": [{"finish_reason": "length"}]},
                )
            )

            fresh_blocks = self._blocks()
            self.assertNotEqual(old_fingerprint, new_fingerprint)
            self.assertIsNone(
                lookup_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=new_fingerprint,
                    identity=new_identity,
                    detection_blocks=fresh_blocks,
                )
            )

            complete_block = fresh_blocks[0]
            complete_block.text = "complete"
            complete_block.texts = ["complete"]
            complete_block.ocr_status = "ok"
            complete_raw = {
                complete_block.block_id: snapshot_raw_ocr_result(complete_block)
            }
            self.assertTrue(
                record_ocr_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=new_fingerprint,
                    identity=new_identity,
                    blocks=[complete_block],
                    raw_results=complete_raw,
                    attempt_count=2,
                    engine_name="PaddleOCRVLSpottingEngine",
                    page_profile={"attempts": [{"finish_reason": "stop"}]},
                )
            )
            restored = lookup_ocr_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=new_fingerprint,
                identity=new_identity,
                detection_blocks=self._blocks(),
            )
            self.assertIsNotNone(restored)
            assert restored is not None
            self.assertEqual(restored.blocks[0].text, "complete")

    def test_translation_checkpoint_uses_ctpr_state_without_sidecar_copy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            blocks = self._blocks()
            blocks[0].text = "first"
            blocks[0].translation = "첫 번째"
            blocks[1].text = "second"
            blocks[1].translation = "두 번째"
            snapshot = snapshot_project_translations(blocks)
            identity = build_translation_identity(
                ocr_fingerprint="a" * 64,
                source_lang="Japanese",
                target_lang="Korean",
                extra_context="",
                translator_key="Custom Local Server(Gemma)",
                translator_engine="CustomLocalGemmaTranslation",
                translator_settings={"chunk_size": 6},
                runtime_identity={
                    "model_sha256": "b" * 64,
                    "runtime_fingerprint": "runtime",
                },
                dictionary_fingerprint="c" * 64,
            )
            fingerprint = build_translation_fingerprint(identity)

            self.assertTrue(
                record_translation_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=blocks,
                )
            )
            manifest = store.lookup_stage(
                "page:00000000",
                "translation",
                fingerprint,
            )
            self.assertIsNotNone(manifest)
            assert manifest is not None
            self.assertEqual(manifest.objects, {})

            current = self._blocks()
            current[0].text = "first"
            current[1].text = "second"
            hit = lookup_translation_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                identity=identity,
                current_blocks=current,
                project_snapshot=snapshot,
            )
            self.assertIsNotNone(hit)
            assert hit is not None
            apply_translation_checkpoint(current, hit)
            self.assertEqual(
                [block.translation for block in current],
                ["첫 번째", "두 번째"],
            )

            changed = [dict(item) for item in snapshot]
            changed[0]["translation"] = "변경됨"
            self.assertIsNone(
                lookup_translation_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    current_blocks=current,
                    project_snapshot=changed,
                )
            )

    def test_inpaint_checkpoint_restores_lossless_image_and_final_mask(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            blocks = self._blocks()
            blocks[0].text = "OCR"
            image = np.arange(12 * 10 * 3, dtype=np.uint8).reshape(
                12,
                10,
                3,
            )
            raw_mask = np.zeros((12, 10), dtype=np.uint8)
            raw_mask[2:5, 3:8] = 255
            final_mask = raw_mask.copy()
            final_mask[5:7, 4:6] = 255
            blocks[0].block_final_mask_pixel_count = 15
            blocks[0].block_mask_bbox = [3, 2, 8, 7]
            blocks[0].block_mask_source = "ctd-refined"
            blocks[0].block_mask_decision = "accepted"
            identity = build_inpaint_identity(
                source_sha256="d" * 64,
                detection_fingerprint="e" * 64,
                ocr_fingerprint="f" * 64,
                blocks=blocks,
                brush_strokes=[],
                runtime={
                    "key": "AOT",
                    "backend": "torch",
                    "precision": "fp32",
                },
                model_identity={
                    "id": "aot",
                    "declared_digests": ["1" * 64],
                },
                hd_strategy={"strategy": "Original"},
                mask_settings={"mask_refiner": "ctd"},
            )
            fingerprint = build_inpaint_fingerprint(identity)

            self.assertTrue(
                record_inpaint_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=blocks,
                    cleaned_image=image,
                    raw_mask=raw_mask,
                    final_mask=final_mask,
                    cleanup_stats={
                        "applied": True,
                        "component_count": 2,
                        "block_count": 1,
                    },
                )
            )
            hit = lookup_inpaint_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                identity=identity,
                source_shape=image.shape,
                current_blocks=blocks,
            )

            self.assertIsNotNone(hit)
            assert hit is not None
            np.testing.assert_array_equal(hit.cleaned_image, image)
            np.testing.assert_array_equal(hit.raw_mask, raw_mask)
            np.testing.assert_array_equal(hit.final_mask, final_mask)
            self.assertTrue(hit.cleanup_stats["applied"])
            self.assertEqual(
                hit.cleaned_decoded_sha256,
                decoded_image_sha256(image),
            )
            restored_blocks = [block.deep_copy() for block in blocks]
            restored_blocks[0].block_final_mask_pixel_count = 0
            restored_blocks[0].block_mask_bbox = None
            restored_blocks[0].block_mask_source = ""
            restored_blocks[0].block_mask_decision = ""
            restore_inpaint_block_state(
                restored_blocks,
                hit.block_states,
            )
            self.assertEqual(
                restored_blocks[0].block_final_mask_pixel_count,
                15,
            )
            self.assertEqual(
                restored_blocks[0].block_mask_bbox,
                [3, 2, 8, 7],
            )
            self.assertEqual(
                restored_blocks[0].block_mask_source,
                "ctd-refined",
            )
            self.assertEqual(
                restored_blocks[0].block_mask_decision,
                "accepted",
            )

    def test_protected_edit_cleanup_schema_misses_old_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            blocks = self._blocks()[:1]
            blocks[0].text = "OCR"
            source_image = np.full((12, 10, 3), 10, dtype=np.uint8)
            protected = np.zeros((12, 10), dtype=np.uint8)
            protected[2:5, 3:8] = 255
            unsafe_image = source_image.copy()
            unsafe_image[protected > 0] = 200
            unsafe_mask = np.full((12, 10), 255, dtype=np.uint8)
            safe_mask = unsafe_mask.copy()
            safe_mask[protected > 0] = 0
            identity_inputs = {
                "source_sha256": "d" * 64,
                "detection_fingerprint": "e" * 64,
                "ocr_fingerprint": "f" * 64,
                "blocks": blocks,
                "brush_strokes": [],
                "runtime": {"key": "AOT", "precision": "fp32"},
                "model_identity": {"id": "aot"},
                "hd_strategy": {"strategy": "Original"},
                "mask_settings": {"mask_refiner": "ctd"},
            }
            old_identity = build_inpaint_identity(**identity_inputs)
            old_identity["cleanup_schema"] = "bubble-residue-duplicate-fill-cuda-v3"
            old_fingerprint = build_inpaint_fingerprint(old_identity)
            self.assertTrue(
                record_inpaint_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=old_fingerprint,
                    identity=old_identity,
                    blocks=blocks,
                    cleaned_image=unsafe_image,
                    raw_mask=unsafe_mask,
                    final_mask=unsafe_mask,
                    cleanup_stats={},
                )
            )

            identity = build_inpaint_identity(**identity_inputs)
            fingerprint = build_inpaint_fingerprint(identity)
            self.assertIsNone(
                lookup_inpaint_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    source_shape=source_image.shape,
                    current_blocks=blocks,
                )
            )

            self.assertTrue(
                record_inpaint_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=blocks,
                    cleaned_image=source_image,
                    raw_mask=unsafe_mask,
                    final_mask=safe_mask,
                    cleanup_stats={},
                )
            )
            hit = lookup_inpaint_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                identity=identity,
                source_shape=source_image.shape,
                current_blocks=blocks,
            )

            self.assertIsNotNone(hit)
            assert hit is not None
            np.testing.assert_array_equal(hit.cleaned_image, source_image)
            np.testing.assert_array_equal(hit.final_mask, safe_mask)
            np.testing.assert_array_equal(
                hit.cleaned_image[protected > 0],
                source_image[protected > 0],
            )

    def test_inpaint_identity_changes_with_processing_action_and_mask(
        self,
    ) -> None:
        blocks = self._blocks()
        blocks[0].text = "OCR"
        blocks[0].semantic_role = "dialogue_bubble"
        blocks[0].processing_action = "translate_inpaint"
        blocks[0].mask_strategy = "bubble_safe"
        common = {
            "source_sha256": "a" * 64,
            "detection_fingerprint": "b" * 64,
            "ocr_fingerprint": "c" * 64,
            "brush_strokes": [],
            "runtime": {
                "key": "AOT",
                "backend": "torch",
                "precision": "fp32",
            },
            "model_identity": {
                "id": "aot",
                "declared_digests": ["1" * 64],
            },
            "hd_strategy": {"strategy": "Original"},
            "mask_settings": {"mask_refiner": "ctd"},
        }

        translate_identity = build_inpaint_identity(
            blocks=blocks,
            **common,
        )
        blocks[0].compound_group_id = blocks[0].block_id
        compound_identity = build_inpaint_identity(
            blocks=blocks,
            **common,
        )
        blocks[0].compound_group_id = ""
        blocks[0].semantic_role = "ui_or_sign"
        blocks[0].processing_action = "preserve"
        blocks[0].mask_strategy = "preserve_original"
        preserve_identity = build_inpaint_identity(
            blocks=blocks,
            **common,
        )

        self.assertNotEqual(
            translate_identity["ordered_blocks_sha256"],
            preserve_identity["ordered_blocks_sha256"],
        )
        self.assertNotEqual(
            translate_identity["ordered_blocks_sha256"],
            compound_identity["ordered_blocks_sha256"],
        )
        self.assertEqual(
            translate_identity["ocr_processing_contract_schema"],
            1,
        )
        self.assertEqual(
            translate_identity["input_schema"],
            "semantic-action-mask-deterministic-ordered-input-brush-v5",
        )
        self.assertEqual(
            translate_identity["cleanup_schema"],
            "bubble-residue-duplicate-fill-cuda-v4",
        )
        self.assertNotEqual(
            build_inpaint_fingerprint(translate_identity),
            build_inpaint_fingerprint(preserve_identity),
        )

    def test_inpaint_checkpoint_compresses_lossless_array_artifacts(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            blocks = self._blocks()
            blocks[0].text = "OCR"
            image = np.zeros((128, 128, 3), dtype=np.uint8)
            raw_mask = np.zeros((128, 128), dtype=np.uint8)
            raw_mask[16:96, 20:104] = 255
            final_mask = raw_mask.copy()
            final_mask[8:12, 8:12] = 255
            identity = build_inpaint_identity(
                source_sha256="a" * 64,
                detection_fingerprint="b" * 64,
                ocr_fingerprint="c" * 64,
                blocks=blocks,
                brush_strokes=[],
                runtime={
                    "key": "AOT",
                    "backend": "torch",
                    "precision": "fp32",
                },
                model_identity={
                    "id": "aot",
                    "declared_digests": ["1" * 64],
                },
                hd_strategy={"strategy": "Original"},
                mask_settings={"mask_refiner": "ctd"},
            )
            fingerprint = build_inpaint_fingerprint(identity)

            self.assertTrue(
                record_inpaint_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=blocks,
                    cleaned_image=image,
                    raw_mask=raw_mask,
                    final_mask=final_mask,
                    cleanup_stats=None,
                )
            )
            stage = store.lookup_stage(
                "page:00000000",
                "inpaint",
                fingerprint,
            )

            self.assertIsNotNone(stage)
            assert stage is not None
            stored_bytes = sum(
                (
                    store.object_root
                    / object_hash[:2]
                    / object_hash
                ).stat().st_size
                for object_hash in stage.objects.values()
            )
            raw_bytes = image.nbytes + raw_mask.nbytes + final_mask.nbytes
            self.assertLess(stored_bytes, raw_bytes // 4)

    def test_inpainter_identity_hashes_model_without_declared_sha256(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.bin"
            model_path.write_bytes(b"local-model")
            spec = ModelSpec(
                id=ModelID.AOT_TORCH,
                url="",
                files=["model.bin"],
                sha256=[None],
                save_dir=tmp,
            )

            with mock.patch.dict(
                ModelDownloader.registry,
                {ModelID.AOT_TORCH: spec},
            ):
                identity = registered_inpainter_model_identity(
                    "AOT",
                    "torch",
                )

            self.assertEqual(
                identity["file_identities"][0]["sha256"],
                hashlib.sha256(b"local-model").hexdigest(),
            )

    def test_render_checkpoint_skips_existing_output_and_materializes_missing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            output_base = Path(tmp) / "translated"
            output_root = Path(tmp) / "translated_001"
            output_root.mkdir()
            output_path = output_root / "page_translated.png"
            expected = b"lossless-render-output"
            output_path.write_bytes(expected)
            blocks = self._blocks()
            blocks[0].text = "first"
            blocks[0].translation = "첫 번째"
            viewer_state = {
                "text_items_state": [
                    {"block_id": "block-a", "text": "첫 번째"}
                ]
            }
            identity = build_render_identity(
                source_sha256="2" * 64,
                translation_fingerprint="3" * 64,
                inpaint_fingerprint="4" * 64,
                inpaint_artifact_sha256="5" * 64,
                blocks=blocks,
                render_settings={"font_family": "Arial"},
                export_settings={
                    "resolved_automatic_output_target": (
                        "individual_images"
                    )
                },
                font_identity={
                    "family": "Arial",
                    "file_sha256": "6" * 64,
                },
                target_language_code="ko",
                output_base_root=str(output_base),
            )
            fingerprint = build_render_fingerprint(identity)

            self.assertTrue(
                record_render_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    blocks=blocks,
                    viewer_state=viewer_state,
                    output_path=str(output_path),
                    output_root=str(output_root),
                )
            )
            project_blocks = snapshot_project_render_blocks(blocks)
            with mock.patch.object(
                store,
                "read_object",
                side_effect=AssertionError(
                    "Existing verified output must not read the CAS object."
                ),
            ):
                existing = lookup_render_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    project_blocks=project_blocks,
                    project_viewer_state=viewer_state,
                    current_output_base_root=str(output_base),
                )
            self.assertIsNotNone(existing)
            assert existing is not None
            self.assertTrue(existing.output_exists)
            self.assertIsNone(existing.output_bytes)

            project_blocks[0]._debug_image_shape = [999, 999]
            volatile_metadata = lookup_render_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                identity=identity,
                project_blocks=project_blocks,
                project_viewer_state=viewer_state,
                current_output_base_root=str(output_base),
            )
            self.assertIsNotNone(volatile_metadata)

            changed_viewer_state = {
                "text_items_state": [
                    {"block_id": "block-a", "text": "사용자 수정"}
                ]
            }
            self.assertIsNone(
                lookup_render_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint=fingerprint,
                    identity=identity,
                    project_blocks=project_blocks,
                    project_viewer_state=changed_viewer_state,
                    current_output_base_root=str(output_base),
                )
            )

            output_path.unlink()
            missing = lookup_render_checkpoint(
                store,
                page_key="page:00000000",
                fingerprint=fingerprint,
                identity=identity,
                project_blocks=project_blocks,
                project_viewer_state=viewer_state,
                current_output_base_root=str(output_base),
            )
            self.assertIsNotNone(missing)
            assert missing is not None
            self.assertFalse(missing.output_exists)
            self.assertEqual(
                Path(materialize_render_checkpoint_output(missing)).read_bytes(),
                expected,
            )

    def test_debug_exports_do_not_change_render_checkpoint_identity(
        self,
    ) -> None:
        common = {
            "source_sha256": "2" * 64,
            "translation_fingerprint": "3" * 64,
            "inpaint_fingerprint": "4" * 64,
            "inpaint_artifact_sha256": "5" * 64,
            "blocks": self._blocks(),
            "render_settings": {"font_family": "Arial"},
            "font_identity": {
                "family": "Arial",
                "file_sha256": "6" * 64,
            },
            "target_language_code": "ko",
            "output_base_root": "C:/output",
        }
        baseline = build_render_identity(
            **common,
            export_settings={
                "resolved_automatic_output_target": "individual_images",
                "resolved_automatic_output_image_format": "png",
                "export_raw_text": False,
                "export_inpainted_image": False,
                "export_ocr_debug": False,
                "export_raw_mask": False,
            },
        )
        diagnostics_enabled = build_render_identity(
            **common,
            export_settings={
                "resolved_automatic_output_target": "individual_images",
                "resolved_automatic_output_image_format": "png",
                "export_raw_text": True,
                "export_inpainted_image": True,
                "export_ocr_debug": True,
                "export_raw_mask": True,
            },
        )
        changed_output = build_render_identity(
            **common,
            export_settings={
                "resolved_automatic_output_target": "individual_images",
                "resolved_automatic_output_image_format": "webp",
                "export_ocr_debug": True,
            },
        )

        self.assertEqual(
            build_render_fingerprint(baseline),
            build_render_fingerprint(diagnostics_enabled),
        )
        self.assertNotEqual(
            build_render_fingerprint(baseline),
            build_render_fingerprint(changed_output),
        )

    def test_render_materialization_rejects_tampered_bytes_before_writing(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "translated"
            output_path = output_root / "page.png"
            result = RenderCheckpointResult(
                output_path=str(output_path),
                output_root=str(output_root),
                output_sha256=hashlib.sha256(b"expected").hexdigest(),
                output_bytes=b"tampered",
                output_exists=False,
            )

            with self.assertRaises(ValueError):
                materialize_render_checkpoint_output(result)

            self.assertFalse(output_root.exists())
            self.assertFalse(output_path.exists())

    def test_render_materialization_propagates_cancel_after_fsync(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            output_path = output_root / "page.png"
            payload = b"synthetic checkpoint output"
            result = RenderCheckpointResult(
                str(output_path), str(output_root), hashlib.sha256(payload).hexdigest(),
                payload, False,
            )
            cancelled = OperationCancelledError("example cancellation")
            synced = False
            fsync = os.fsync

            def fsync_then_cancel(fd):
                nonlocal synced
                fsync(fd)
                synced = True

            def check_cancelled():
                if synced:
                    raise cancelled

            with mock.patch.object(os, "fsync", new=fsync_then_cancel):
                with self.assertRaises(OperationCancelledError) as raised:
                    materialize_render_checkpoint_output(result, check_cancelled=check_cancelled)

            self.assertIs(raised.exception, cancelled)
            self.assertTrue(synced)
            self.assertEqual(list(output_root.iterdir()), [])

            self.assertEqual(materialize_render_checkpoint_output(result), str(output_path))
            with self.assertRaises(FileExistsError):
                materialize_render_checkpoint_output(result)
            self.assertEqual(output_path.read_bytes(), payload)
            self.assertEqual(list(output_root.iterdir()), [output_path])

    def test_skipped_stage_fingerprint_is_stage_specific(self) -> None:
        common = {
            "source_sha256": "1" * 64,
            "detection_fingerprint": "2" * 64,
            "reason": "no_text_detected",
        }
        translation = build_skipped_stage_fingerprint(
            stage="translation",
            **common,
        )
        inpaint = build_skipped_stage_fingerprint(
            stage="inpaint",
            **common,
        )

        self.assertNotEqual(translation, inpaint)
        self.assertEqual(len(translation), 64)
        with self.assertRaises(ValueError):
            build_skipped_stage_fingerprint(stage="render", **common)

    def test_render_checkpoint_rejects_output_outside_owned_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _project, _reference, store = self._store(tmp)
            output_root = Path(tmp) / "owned"
            output_root.mkdir()
            outside = Path(tmp) / "outside.png"
            outside.write_bytes(b"outside")

            self.assertFalse(
                record_render_checkpoint(
                    store,
                    page_key="page:00000000",
                    fingerprint="7" * 64,
                    identity={"render": "identity"},
                    blocks=self._blocks(),
                    viewer_state={"text_items_state": []},
                    output_path=str(outside),
                    output_root=str(output_root),
                )
            )

    def test_manual_page_invalidation_removes_only_ocr_and_downstream(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_file, reference, store = self._store(tmp)
            fingerprints = {
                "detection": "6" * 64,
                "ocr": "7" * 64,
                "translation": "8" * 64,
                "inpaint": "a" * 64,
            }
            for page_key in ("page:00000000", "page:00000001"):
                for stage, fingerprint in fingerprints.items():
                    self.assertTrue(
                        store.record_stage(
                            page_key,
                            stage,
                            fingerprint,
                            payload={"stage": stage},
                        )
                    )
            main = SimpleNamespace(
                project_file=str(project_file),
                project_checkpoint_reference=reference.to_dict(),
                image_files=["page-1.png", "page-2.png"],
            )

            removed = invalidate_project_page_checkpoints(
                main,
                "page-1.png",
                stage="ocr",
            )

            self.assertEqual(removed, 3)
            self.assertIsNotNone(
                store.lookup_stage(
                    "page:00000000",
                    "detection",
                    fingerprints["detection"],
                )
            )
            self.assertIsNone(
                store.lookup_stage(
                    "page:00000000",
                    "ocr",
                    fingerprints["ocr"],
                )
            )
            self.assertIsNone(
                store.lookup_stage(
                    "page:00000000",
                    "inpaint",
                    fingerprints["inpaint"],
                )
            )
            self.assertIsNotNone(
                store.lookup_stage(
                    "page:00000001",
                    "ocr",
                    fingerprints["ocr"],
                )
            )
            self.assertIsNotNone(
                store.lookup_stage(
                    "page:00000001",
                    "inpaint",
                    fingerprints["inpaint"],
                )
            )

    def test_detection_identity_covers_runtime_models_and_reading_order(self) -> None:
        settings = SimpleNamespace(
            get_tool_selection=lambda _name: "RT-DETR-v2",
            is_gpu_enabled=lambda: False,
        )
        with mock.patch(
            "modules.utils.device.get_providers",
            return_value=["CPUExecutionProvider"],
        ):
            japanese = build_detection_identity(
                settings,
                source_lang_english="Japanese",
            )
            english = build_detection_identity(
                settings,
                source_lang_english="English",
            )

        self.assertIsNotNone(japanese)
        assert japanese is not None and english is not None
        self.assertTrue(japanese["right_to_left"])
        self.assertFalse(english["right_to_left"])
        self.assertEqual(len(japanese["model"]["sha256"]), 64)
        self.assertEqual(len(japanese["font_model"]["sha256"]), 64)
        self.assertEqual(
            japanese["runtime"]["selected_providers"],
            ["CPUExecutionProvider"],
        )
        self.assertNotEqual(
            build_detection_fingerprint(
                source_sha256="9" * 64,
                identity=japanese,
            ),
            build_detection_fingerprint(
                source_sha256="9" * 64,
                identity=english,
            ),
        )

    def test_page_key_is_project_order_stable_and_duplicate_safe(self) -> None:
        main = SimpleNamespace(
            image_files=["same.png", "same-copy.png"],
        )

        self.assertEqual(
            project_checkpoint_page_key(main, "same.png"),
            "page:00000000",
        )
        self.assertEqual(
            project_checkpoint_page_key(main, "same-copy.png"),
            "page:00000001",
        )

    def test_old_project_waits_for_saved_reference_before_creating_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project_file = Path(tmp) / "legacy.ctpr"
            project_file.write_bytes(b"legacy")
            reference = checkpoint_reference_for_save(None, project_file)
            main = SimpleNamespace(
                project_file=str(project_file),
                project_kind="project",
                project_checkpoint_reference=reference.to_dict(),
                project_checkpoint_reference_persisted=False,
                settings_page=SimpleNamespace(
                    get_project_checkpoint_settings=lambda: {
                        "enabled": True,
                    }
                ),
            )

            self.assertIsNone(
                open_project_stage_checkpoint_store(
                    main,
                    initialize=True,
                )
            )
            self.assertFalse(Path(f"{project_file}.cache").exists())

            main.project_checkpoint_reference_persisted = True
            captured_settings = SimpleNamespace(
                get_project_checkpoint_settings=lambda: {"enabled": True}
            )
            main.settings_page = SimpleNamespace(
                get_project_checkpoint_settings=lambda: {"enabled": False}
            )
            store = open_project_stage_checkpoint_store(
                main,
                initialize=True,
                settings_page=captured_settings,
            )
            self.assertIsNotNone(store)
            self.assertTrue(Path(f"{project_file}.cache").is_dir())

    def test_recovery_store_is_scoped_to_inputs_and_frozen_settings(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary) / "user-data"
            settings = SimpleNamespace(
                get_project_checkpoint_settings=lambda: {"enabled": True}
            )
            first_input = os.path.join(temporary, "page-1.png")
            second_input = os.path.join(temporary, "page-2.png")
            main = SimpleNamespace(
                project_file=None,
                project_kind=PROJECT_KIND_SINGLE,
                image_files=[first_input, second_input],
                settings_page=settings,
            )
            with mock.patch(
                "app.projects.stage_checkpoints.get_user_data_dir",
                return_value=str(data_root),
            ):
                first = open_stage_checkpoint_store(
                    main,
                    image_paths=[first_input],
                    settings_identity_sha256="a" * 64,
                    initialize=True,
                )
                same_scope = open_stage_checkpoint_store(
                    main,
                    image_paths=[second_input],
                    settings_identity_sha256="a" * 64,
                    initialize=True,
                )
                changed_settings = open_stage_checkpoint_store(
                    main,
                    image_paths=[first_input],
                    settings_identity_sha256="b" * 64,
                    initialize=True,
                )
                changed_inputs = open_stage_checkpoint_store(
                    SimpleNamespace(
                        project_file=None,
                        project_kind=PROJECT_KIND_SINGLE,
                        image_files=[first_input],
                        settings_page=settings,
                    ),
                    image_paths=[first_input],
                    settings_identity_sha256="a" * 64,
                    initialize=True,
                )

            self.assertIsNotNone(first)
            self.assertIsNotNone(same_scope)
            self.assertIsNotNone(changed_settings)
            self.assertIsNotNone(changed_inputs)
            assert first is not None
            assert same_scope is not None
            assert changed_settings is not None
            assert changed_inputs is not None
            self.assertEqual(first.project_file, same_scope.project_file)
            self.assertEqual(first.reference, same_scope.reference)
            self.assertNotEqual(first.project_file, changed_settings.project_file)
            self.assertNotEqual(first.project_file, changed_inputs.project_file)
            self.assertEqual(first.object_byte_limit, 8 * 1024**3)

    def test_recovery_store_respects_disabled_setting_and_series_item_identity(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary) / "user-data"
            disabled_settings = SimpleNamespace(
                get_project_checkpoint_settings=lambda: {"enabled": False}
            )
            disabled_main = SimpleNamespace(
                project_file=None,
                project_kind=PROJECT_KIND_SINGLE,
                image_files=[os.path.join(temporary, "page.png")],
                settings_page=disabled_settings,
            )
            with mock.patch(
                "app.projects.stage_checkpoints.get_user_data_dir",
                return_value=str(data_root),
            ):
                self.assertIsNone(
                    open_stage_checkpoint_store(
                        disabled_main,
                        image_paths=disabled_main.image_files,
                        settings_identity_sha256="a" * 64,
                        initialize=True,
                    )
                )
                series_main = SimpleNamespace(
                    project_file="series.seriesctpr",
                    project_kind=PROJECT_KIND_SERIES,
                    settings_page=SimpleNamespace(
                        get_project_checkpoint_settings=lambda: {"enabled": True}
                    ),
                    series_ctrl=SimpleNamespace(
                        is_child_project_active=lambda: True,
                        series_file="series.seriesctpr",
                        active_child_item_id="item-1",
                    ),
                )
                first = open_stage_checkpoint_store(
                    series_main,
                    image_paths=["transient/page.png"],
                    settings_identity_sha256="a" * 64,
                    initialize=True,
                )
                series_main.series_ctrl.active_child_item_id = "item-2"
                second = open_stage_checkpoint_store(
                    series_main,
                    image_paths=["transient/page.png"],
                    settings_identity_sha256="a" * 64,
                    initialize=True,
                )

            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            assert first is not None
            assert second is not None
            self.assertNotEqual(first.project_file, second.project_file)

    def test_project_glossary_changes_translation_checkpoint_identity(self) -> None:
        identity_args = {
            "ocr_fingerprint": "a" * 64,
            "source_lang": "Japanese",
            "target_lang": "Korean",
            "extra_context": "",
            "translator_key": "Custom Service",
            "translator_engine": "CustomServiceTranslation",
            "translator_settings": {"model": "example"},
            "runtime_identity": {},
            "dictionary_fingerprint": "b" * 64,
        }
        first = build_translation_identity(
            **identity_args,
            project_glossary_sha256="c" * 64,
        )
        second = build_translation_identity(
            **identity_args,
            project_glossary_sha256="d" * 64,
        )

        self.assertEqual(first["project_glossary_sha256"], "c" * 64)
        self.assertNotEqual(
            build_translation_fingerprint(first),
            build_translation_fingerprint(second),
        )


if __name__ == "__main__":
    unittest.main()
