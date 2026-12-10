from __future__ import annotations

import os
import hashlib
import pikepdf
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from app.projects.project_types import (
    PROJECT_KIND_SERIES,
    PROJECT_KIND_SINGLE,
    ensure_project_extension,
    has_project_file_extension,
    is_series_project_file,
    is_single_project_file,
    project_file_filter_for_kind,
)
from app.projects.series_state_v1 import (
    add_series_paths,
    build_series_item_from_path,
    create_series_project,
    filter_series_candidate_paths,
    load_series_project,
    materialize_series_child_project,
    merge_series_global_settings,
    normalize_series_global_settings,
    normalize_series_queue_runtime,
    normalize_series_recovery_state,
    normalize_series_settings,
    relative_series_source_path,
    scan_series_source_files,
    update_series_item_manual_status,
    update_series_queue_runtime,
)
from app.projects.project_state_v2 import (
    close_cached_connection,
    load_state_from_proj_file_v2,
    save_state_to_proj_file_v2,
)
from modules.utils.file_handler import FileHandler


class SeriesStateTests(unittest.TestCase):
    def test_scan_series_source_files_finds_supported_inputs_and_skips_series_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            nested = os.path.join(temp_dir, "nested", "chapter")
            os.makedirs(nested, exist_ok=True)
            keep_paths = [
                os.path.join(temp_dir, "001.png"),
                os.path.join(nested, "002.jpg"),
                os.path.join(nested, "003.jp2"),
                os.path.join(nested, "existing.ctpr"),
            ]
            skip_paths = [
                os.path.join(temp_dir, "ignore.txt"),
                os.path.join(nested, "series.seriesctpr"),
            ]
            for path in keep_paths + skip_paths:
                with open(path, "wb") as fh:
                    fh.write(b"x")

            result = scan_series_source_files(temp_dir)

            self.assertEqual(result, sorted(os.path.abspath(path) for path in keep_paths))
            self.assertNotIn(os.path.abspath(skip_paths[1]), result)

    def test_relative_series_source_path_uses_root_relative_path(self) -> None:
        root = os.path.join("C:/tmp", "series-root")
        target = os.path.join(root, "nested", "page.png")
        self.assertEqual(
            relative_series_source_path(root, target).replace("\\", "/"),
            "nested/page.png",
        )

    def test_normalize_series_settings_clamps_and_defaults(self) -> None:
        normalized = normalize_series_settings(
            {
                "queue_failure_policy": "unknown",
                "retry_count": -5,
                "retry_delay_sec": -3,
                "auto_open_failed_child": 0,
            }
        )
        self.assertEqual(normalized["queue_failure_policy"], "stop")
        self.assertEqual(normalized["retry_count"], 0)
        self.assertEqual(normalized["retry_delay_sec"], 0)
        self.assertFalse(normalized["auto_open_failed_child"])
        self.assertTrue(normalized["resume_from_first_incomplete"])

    def test_normalize_series_global_settings_sanitizes_fields(self) -> None:
        normalized = normalize_series_global_settings(
            {
                "source_language": " Japanese ",
                "target_language": " Korean ",
                "ocr": " paddleocr_vl ",
                "translator": "gemma_local",
                "workflow_mode": "stage_batched_pipeline",
                "use_gpu": 0,
                "export_settings": {"export_raw_mask": True},
                "render_settings": {"alignment_id": 1},
            }
        )
        self.assertEqual(normalized["source_language"], "Japanese")
        self.assertEqual(normalized["target_language"], "Korean")
        self.assertEqual(normalized["ocr"], "paddleocr_vl")
        self.assertEqual(normalized["translator"], "Custom Local Server(Gemma)")
        self.assertEqual(normalized["workflow_mode"], "stage_batched_pipeline")
        self.assertFalse(normalized["use_gpu"])
        self.assertEqual(normalized["export_settings"], {"export_raw_mask": True})
        self.assertEqual(normalized["render_settings"], {"alignment_id": 1})

    def test_normalize_series_global_settings_accepts_localized_gemma_label(self) -> None:
        normalized = normalize_series_global_settings(
            {
                "translator": "사용자 지정 로컬 서버(Gemma)",
                "render_settings": {"font_family": "Ownglyph gumama3"},
                "export_settings": {"export_raw_mask": True},
            }
        )

        self.assertEqual(normalized["translator"], "Custom Local Server(Gemma)")
        self.assertEqual(normalized["render_settings"]["font_family"], "Ownglyph gumama3")
        self.assertTrue(normalized["export_settings"]["export_raw_mask"])

    def test_merge_series_global_settings_preserves_nested_render_export(self) -> None:
        merged = merge_series_global_settings(
            {
                "source_language": "Japanese",
                "target_language": "Korean",
                "ocr": "best_local",
                "translator": "Custom Local Server(Gemma)",
                "workflow_mode": "stage_batched_pipeline",
                "use_gpu": True,
                "render_settings": {"font_family": "Ownglyph gumama3", "max_font_size": 40},
                "export_settings": {"export_raw_mask": True},
            },
            {
                "translator": "gemma_local",
                "use_gpu": False,
            },
        )

        self.assertEqual(merged["translator"], "Custom Local Server(Gemma)")
        self.assertFalse(merged["use_gpu"])
        self.assertEqual(merged["render_settings"]["font_family"], "Ownglyph gumama3")
        self.assertEqual(merged["render_settings"]["max_font_size"], 40)
        self.assertTrue(merged["export_settings"]["export_raw_mask"])

    def test_normalize_series_queue_runtime_defaults_to_idle_pause_safe_shape(self) -> None:
        runtime = normalize_series_queue_runtime(
            {
                "queue_state": "unknown",
                "pause_requested": 1,
                "pending_item_ids": ["a", "", None],
                "completed_item_ids": ["b", ""],
                "failed_item_ids": ["c", ""],
                "skipped_item_ids": ["d", ""],
                "retry_remaining_by_item": {"x": -1, "": 3},
            }
        )
        self.assertEqual(runtime["queue_state"], "idle")
        self.assertTrue(runtime["pause_requested"])
        self.assertEqual(runtime["pending_item_ids"], ["a"])
        self.assertEqual(runtime["completed_item_ids"], ["b"])
        self.assertEqual(runtime["failed_item_ids"], ["c"])
        self.assertEqual(runtime["skipped_item_ids"], ["d"])
        self.assertEqual(runtime["retry_remaining_by_item"], {"x": 0})

    def test_filter_series_candidate_paths_blocks_existing_and_duplicate_inputs(self) -> None:
        filtered = filter_series_candidate_paths(
            existing_source_paths=["/tmp/a.png"],
            candidate_paths=["/tmp/a.png", "/tmp/b.jp2", "/tmp/b.jp2", "/tmp/c.ctpr"],
        )
        self.assertEqual(filtered["accepted"], [os.path.abspath("/tmp/b.jp2"), os.path.abspath("/tmp/c.ctpr")])
        self.assertEqual(filtered["skipped_existing"], [os.path.abspath("/tmp/a.png")])
        self.assertEqual(filtered["skipped_duplicates"], [os.path.abspath("/tmp/b.jp2")])

    def test_normalize_series_recovery_state_converts_running_to_paused(self) -> None:
        manifest = {
            "series_queue_runtime": {
                "queue_state": "running",
                "active_item_id": "item-2",
                "pending_item_ids": ["item-3"],
                "completed_item_ids": ["item-1"],
            }
        }
        items = [
            {"series_item_id": "item-1", "queue_index": 1, "status": "done"},
            {"series_item_id": "item-2", "queue_index": 2, "status": "running"},
            {"series_item_id": "item-3", "queue_index": 3, "status": "pending"},
        ]
        next_manifest, next_items, changed = normalize_series_recovery_state(manifest, items)
        self.assertTrue(changed)
        self.assertEqual(next_manifest["series_queue_runtime"]["queue_state"], "paused")
        self.assertEqual(next_manifest["series_queue_runtime"]["active_item_id"], "item-2")
        self.assertEqual(next_manifest["series_queue_runtime"]["pending_item_ids"], ["item-2", "item-3"])
        self.assertEqual(
            [item["status"] for item in next_items],
            ["done", "pending", "pending"],
        )

    def _manual_status_series(self, temp_dir: str, initial_status: str) -> str:
        series_path = os.path.join(temp_dir, f"manual-{initial_status}.seriesctpr")
        blob_hash = f"hash-{initial_status}"
        item = {
            "series_item_id": "item-1",
            "queue_index": 1,
            "display_name": "example_child.ctpr",
            "source_kind": "ctpr_import",
            "source_origin_path": os.path.join(temp_dir, "example_child.ctpr"),
            "source_origin_relpath": "example_child.ctpr",
            "imported_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "status": initial_status,
            "embedded_project_blob_hash": blob_hash,
            "child_page_count": None,
        }
        create_series_project(
            series_path,
            root_dir=temp_dir,
            items=[item],
            embedded_projects=[
                {
                    "project_hash": blob_hash,
                    "display_name": "example_child.ctpr",
                    "project_size": 7,
                    "project_blob": b"project",
                }
            ],
        )
        update_series_queue_runtime(
            series_path,
            queue_state="running" if initial_status == "running" else "paused",
            pause_requested=True,
            pending_item_ids=["item-1"] if initial_status == "pending" else [],
            active_item_id="item-1" if initial_status == "running" else None,
            completed_item_ids=["item-1"] if initial_status == "done" else [],
            failed_item_ids=["item-1"] if initial_status == "failed" else [],
            skipped_item_ids=["item-1"] if initial_status == "skipped" else [],
            failed_item_id="item-1" if initial_status == "failed" else None,
            retry_remaining_by_item={"item-1": 2},
        )
        return series_path

    def test_manual_status_change_rebuilds_runtime_for_supported_source_statuses(self) -> None:
        source_statuses = ["pending", "done", "running", "failed", "skipped"]
        target_statuses = ["pending", "done"]
        for initial_status in source_statuses:
            for target_status in target_statuses:
                with self.subTest(initial_status=initial_status, target_status=target_status):
                    with tempfile.TemporaryDirectory() as temp_dir:
                        series_path = self._manual_status_series(temp_dir, initial_status)

                        update_series_item_manual_status(
                            series_path,
                            series_item_id="item-1",
                            status=target_status,
                        )

                        loaded = load_series_project(series_path)
                        item = loaded["items"][0]
                        runtime = loaded["manifest"]["series_queue_runtime"]
                        self.assertEqual(item["status"], target_status)
                        self.assertEqual(
                            runtime["pending_item_ids"],
                            ["item-1"] if target_status == "pending" else [],
                        )
                        self.assertEqual(
                            runtime["completed_item_ids"],
                            ["item-1"] if target_status == "done" else [],
                        )
                        self.assertEqual(runtime["failed_item_ids"], [])
                        self.assertEqual(runtime["skipped_item_ids"], [])
                        self.assertIsNone(runtime["failed_item_id"])
                        self.assertIsNone(runtime["active_item_id"])
                        self.assertEqual(runtime["retry_remaining_by_item"], {})
                        self.assertFalse(runtime["pause_requested"])
                        self.assertEqual(
                            runtime["queue_state"],
                            "paused" if target_status == "pending" else "idle",
                        )

    def test_manual_status_change_rejects_runtime_only_status_targets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            series_path = self._manual_status_series(temp_dir, "pending")

            with self.assertRaises(ValueError):
                update_series_item_manual_status(
                    series_path,
                    series_item_id="item-1",
                    status="running",
                )

    def test_project_type_helpers_cover_series_extension(self) -> None:
        self.assertTrue(has_project_file_extension("test.ctpr"))
        self.assertTrue(has_project_file_extension("test.seriesctpr"))
        self.assertTrue(is_single_project_file("test.ctpr"))
        self.assertTrue(is_series_project_file("test.seriesctpr"))
        self.assertEqual(
            ensure_project_extension("/tmp/series", ".seriesctpr"),
            os.path.abspath("/tmp/series.seriesctpr"),
        )
        self.assertIn(".ctpr", project_file_filter_for_kind(PROJECT_KIND_SINGLE))
        self.assertIn(".seriesctpr", project_file_filter_for_kind(PROJECT_KIND_SERIES))

    def test_create_and_load_series_project_with_embedded_child_blob(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            series_path = os.path.join(temp_dir, "queue.seriesctpr")
            payload = b"fake-ctpr-payload"
            blob_hash = hashlib.sha256(payload).hexdigest()
            item = {
                "series_item_id": "item-1",
                "queue_index": 1,
                "display_name": "child.ctpr",
                "source_kind": "ctpr_import",
                "source_origin_path": os.path.join(temp_dir, "child.ctpr"),
                "source_origin_relpath": "child.ctpr",
                "imported_at": "2026-01-01T00:00:00",
                "updated_at": "2026-01-01T00:00:00",
                "status": "pending",
                "embedded_project_blob_hash": blob_hash,
                "child_page_count": None,
            }
            project = {
                "project_hash": blob_hash,
                "display_name": "child.ctpr",
                "project_size": len(payload),
                "project_blob": payload,
            }
            create_series_project(
                series_path,
                root_dir=temp_dir,
                items=[item],
                embedded_projects=[project],
            )

            loaded = load_series_project(series_path)
            self.assertEqual(loaded["manifest"]["series_project_type"], PROJECT_KIND_SERIES)
            self.assertEqual(len(loaded["items"]), 1)

            with mock.patch(
                "app.projects.series_state_v1.load_series_project_blob",
                side_effect=AssertionError("child materialization must stream"),
            ):
                child_path = materialize_series_child_project(
                    series_path,
                    loaded["items"][0],
                    temp_dir=temp_dir,
                )
            with open(child_path, "rb") as fh:
                self.assertEqual(fh.read(), payload)

    def test_series_create_and_add_pass_captured_pdf_format(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = os.path.join(temp_dir, "source.pdf")
            series_path = os.path.join(temp_dir, "queue.seriesctpr")
            with pikepdf.new() as pdf:
                pdf.add_blank_page(page_size=(72, 72))
                pdf.save(pdf_path)
            create_series_project(
                series_path,
                root_dir=temp_dir,
                items=[],
                embedded_projects=[],
            )
            original_prepare = FileHandler.prepare_files
            captured_formats = []

            def prepare_spy(
                handler,
                file_paths,
                extend=False,
                progress_callback=None,
                import_format="png",
            ):
                captured_formats.append(import_format)
                return original_prepare(
                    handler,
                    file_paths,
                    extend,
                    progress_callback,
                    import_format,
                )

            with mock.patch.object(FileHandler, "prepare_files", new=prepare_spy):
                build_series_item_from_path(
                    pdf_path,
                    root_dir=temp_dir,
                    queue_index=1,
                    source_lang="Japanese",
                    target_lang="Korean",
                    pdf_import_format="jpeg",
                )
                add_series_paths(
                    series_path,
                    root_dir=temp_dir,
                    paths=[pdf_path],
                    source_lang="Japanese",
                    target_lang="Korean",
                    pdf_import_format="jpeg",
                )

            self.assertEqual(captured_formats, ["jpeg", "jpeg"])

    def test_series_child_round_trip_preserves_project_glossary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            child_path = os.path.join(temp_dir, "child.ctpr")
            series_path = os.path.join(temp_dir, "series.seriesctpr")
            glossary = [{"source": "north", "translation": "북쪽"}]

            def project_context(project_glossary):
                return SimpleNamespace(
                    curr_img_idx=-1,
                    webtoon_mode=False,
                    image_files=[],
                    export_source_by_path={},
                    image_states={},
                    image_data={},
                    image_history={},
                    in_memory_history={},
                    current_history_index={},
                    displayed_images=set(),
                    loaded_images=[],
                    image_patches={},
                    project_glossary=project_glossary,
                    project_output_preferences={},
                    settings_page=SimpleNamespace(
                        get_llm_settings=lambda: {"extra_context": ""}
                    ),
                    image_viewer=SimpleNamespace(webtoon_view_state={}),
                    batch_report_ctrl=SimpleNamespace(
                        export_latest_report_for_project=lambda: None,
                        import_latest_report_from_project=lambda *_args, **_kwargs: None,
                    ),
                )

            save_state_to_proj_file_v2(project_context(glossary), child_path)
            with open(child_path, "rb") as child_file:
                payload = child_file.read()
            project_hash = hashlib.sha256(payload).hexdigest()
            item = {
                "series_item_id": "child-1",
                "queue_index": 1,
                "display_name": "child.ctpr",
                "source_kind": "ctpr_import",
                "source_origin_path": child_path,
                "source_origin_relpath": "child.ctpr",
                "imported_at": "2026-01-01T00:00:00",
                "updated_at": "2026-01-01T00:00:00",
                "status": "pending",
                "embedded_project_blob_hash": project_hash,
            }
            create_series_project(
                series_path,
                root_dir=temp_dir,
                items=[item],
                embedded_projects=[
                    {
                        "project_hash": project_hash,
                        "display_name": "child.ctpr",
                        "project_size": len(payload),
                        "project_blob": payload,
                    }
                ],
            )
            loaded = load_series_project(series_path)
            restored_child_path = materialize_series_child_project(
                series_path,
                loaded["items"][0],
                temp_dir=temp_dir,
            )
            restored = project_context([])
            try:
                load_state_from_proj_file_v2(restored, restored_child_path)
                self.assertEqual(restored.project_glossary, glossary)
            finally:
                close_cached_connection(child_path)
                close_cached_connection(restored_child_path)


if __name__ == "__main__":
    unittest.main()
