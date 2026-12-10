from __future__ import annotations

import inspect
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.projects.stage_checkpoints import decoded_image_sha256  # noqa: E402
from pipeline.stage_batched_processor import (  # noqa: E402
    StageBatchedProcessor,
    StagePageContext,
)


def _page(name: str, *, failed: str = "", with_image: bool = True) -> StagePageContext:
    ctx = StagePageContext(
        image_path=f"C:/pages/{name}",
        image_name=name,
        source_lang="Japanese",
        target_lang="Korean",
    )
    if with_image:
        ctx.image = np.zeros((8, 8, 3), dtype=np.uint8)
    if failed:
        ctx.failed_stage = failed
        ctx.failed_reason = f"{failed} blew up"
    return ctx


class _Recorder:
    """폴백이 실제로 파일을 남겼는지 본다."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.exports: list[tuple[str, int]] = []
        self.summaries: dict[str, dict] = {}
        self.events: list[tuple[str, dict]] = []
        self.preflight_errors: list[tuple[str, str]] = []

    def existing_output(self, name: str) -> str:
        """정상 렌더가 이미 남긴 파일을 흉내낸다."""

        path = self.out_dir / name
        Image.new("RGB", (8, 8), (1, 2, 3)).save(path)
        return str(path)


def _processor(recorder: _Recorder, *, export_fails: set[str] | None = None):
    processor = object.__new__(StageBatchedProcessor)
    processor._released_page_buffer_bytes = 0
    failing = export_fails or set()

    def write_export(directory, token, image_path, image, patches, viewer, settings, **kw):
        name = Path(image_path).name
        if name in failing:
            raise OSError("disk full")
        recorder.exports.append((name, int(kw["page_index"])))
        # 정합성 검사는 디스크의 파일을 본다. 폴백도 진짜 파일을 남겨야 한다.
        written = recorder.out_dir / name
        Image.new("RGB", (8, 8), (4, 5, 6)).save(written)
        return (str(written), str(recorder.out_dir))

    processor._write_final_render_export = write_export
    processor._emit_benchmark_event = lambda tag, **kw: recorder.events.append((tag, kw))
    processor._stage_tr = lambda text: text

    image_ctrl = types.SimpleNamespace(
        update_processing_summary=lambda path, payload: recorder.summaries.setdefault(
            Path(path).name, {}
        ).update(payload),
        load_image=lambda path: np.zeros((8, 8, 3), dtype=np.uint8),
    )
    batch_report = types.SimpleNamespace(
        register_preflight_error=lambda title, details="": recorder.preflight_errors.append(
            (title, details)
        )
    )
    processor.main_page = types.SimpleNamespace(
        image_ctrl=image_ctrl,
        batch_report_ctrl=batch_report,
    )
    return processor


class OutputReconciliationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out_dir = Path(self._tmp.name)

    def _recorder(self) -> _Recorder:
        return _Recorder(self.out_dir)

    def test_existing_output_releases_page_buffers_after_success_recording(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("cached.png")
        ctx.inpaint_input_img = np.ones((8, 8, 3), dtype=np.uint8)
        ctx.raw_mask = np.zeros((8, 8), dtype=np.uint8)
        ctx.mask = np.full((8, 8), 255, dtype=np.uint8)
        ctx.mask_details = {"final_mask": ctx.mask}
        ctx.patches = [{"cleaned": np.zeros((2, 2, 3), dtype=np.uint8)}]
        ctx.source_decoded_sha256 = "source-identity"
        output_path = recorder.existing_output("cached.png")
        ctx.output_path = output_path

        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(summary["output_count"], 1)
        self.assertEqual(ctx.output_path, output_path)
        self.assertEqual(ctx.source_decoded_sha256, "source-identity")
        self.assertIsNone(ctx.image)
        self.assertIsNone(ctx.inpaint_input_img)
        self.assertEqual(ctx.mask_pixel_count, 8 * 8)
        self.assertIsNone(ctx.raw_mask)
        self.assertIsNone(ctx.mask)
        self.assertEqual(ctx.mask_details, {})
        self.assertEqual(ctx.patches, [])

    def test_a_failed_page_still_produces_a_file(self) -> None:
        # 366장 입력에서 347장만 나오던 동작이 정확히 이 지점이었다.
        recorder = self._recorder()
        processor = _processor(recorder)
        pages = [_page("001.png"), _page("002.png", failed="OCR"), _page("003.png")]
        pages[0].output_path = recorder.existing_output("001.png")
        pages[2].output_path = recorder.existing_output("003.png")

        summary = processor._reconcile_page_outputs(pages, export_settings={})

        self.assertEqual(summary["input_count"], 3)
        self.assertEqual(summary["output_count"], 3)
        self.assertEqual(summary["fallback_count"], 1)
        self.assertEqual(summary["missing"], [])
        self.assertEqual(recorder.exports, [("002.png", 1)])

    def test_the_fallback_keeps_the_original_page_index(self) -> None:
        # 아카이브 모드는 페이지 번호로 파일명을 만든다. 순서가 어긋나면 안 된다.
        recorder = self._recorder()
        processor = _processor(recorder)
        pages = [_page(f"{i:03d}.png", failed="OCR") for i in range(1, 5)]
        pages[1].output_path = recorder.existing_output("002.png")

        summary = processor._reconcile_page_outputs(pages, export_settings={})

        self.assertEqual(recorder.exports, [("001.png", 0), ("003.png", 2), ("004.png", 3)])
        self.assertEqual(
            [item["source_unit_index"] for item in summary["fallbacks"]],
            [0, 2, 3],
        )

    def test_an_inpainted_page_falls_back_to_the_cleaned_image(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("010.png", failed="Translator")
        ctx.inpaint_input_img = np.full((8, 8, 3), 7, dtype=np.uint8)

        processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(ctx.output_fallback_kind, "inpainted")

    def test_inpainted_fallback_has_no_text_output_relation_or_completed_quality(self) -> None:
        from app.controllers.batch_report import BatchReportController
        from modules.utils.run_report import build_run_report
        from modules.utils.textblock import TextBlock

        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("013.png")
        block = TextBlock(
            text_bbox=np.asarray([1, 1, 6, 6]),
            text="example text",
            block_id="example-fallback-unit",
        )
        block.translation = "example translated text"
        ctx.blk_list = [block]
        ctx.inpaint_input_img = np.full((8, 8, 3), 7, dtype=np.uint8)
        StageBatchedProcessor._record_source_unit_roster(ctx)
        StageBatchedProcessor._record_source_output_relations(
            ctx,
            ctx.blk_list,
            output_observed=False,
        )
        StageBatchedProcessor._record_source_unit_translation_results(
            ctx,
            ctx.blk_list,
            ctx.blk_list,
        )
        ctx.output_path = recorder.existing_output("render-before-fallback.png")
        self.assertEqual(
            processor._page_outcomes([ctx])[0]["source_units"][0][
                "output_relation_status"
            ],
            "observed",
        )

        rendered_blocks = []
        write_final_render_export = processor._write_final_render_export

        def capture_export_blocks(directory, token, image_path, image, blocks, viewer, settings, **kwargs):
            rendered_blocks.append(list(blocks))
            return write_final_render_export(
                directory,
                token,
                image_path,
                image,
                blocks,
                viewer,
                settings,
                **kwargs,
            )

        processor._write_final_render_export = capture_export_blocks
        ctx.output_path = str(self.out_dir / "missing-render.png")
        output = processor._reconcile_page_outputs([ctx], export_settings={})
        outcome = processor._page_outcomes([ctx])[0]
        report = build_run_report(
            telemetry=None,
            total_wall_sec=1.0,
            page_outcomes=[outcome],
            output_summary=output,
            terminal_status="completed",
            processing_status="completed",
            report_status="completed",
            cleanup_status="completed",
        )
        report_main = types.SimpleNamespace(
            image_files=[ctx.image_path],
            image_states={ctx.image_path: {"skip": False}},
        )
        report_controller = BatchReportController(report_main)
        report_controller.start_batch_report([ctx.image_path])
        report_controller.register_batch_output(ctx.image_path, ctx.output_path)
        report_controller.register_pipeline_run_report(report)
        export_block_reason = report_controller.auto_export_ineligibility_reason(
            processing_status="completed",
            application_cleanup_status="completed",
            archive_status="not_applicable",
        )

        self.assertEqual(ctx.output_fallback_kind, "inpainted")
        self.assertTrue(Path(ctx.output_path).is_file())
        self.assertEqual(output["output_count"], 1)
        self.assertEqual(output["fallback_count"], 1)
        self.assertEqual(rendered_blocks, [[]])
        self.assertEqual(outcome["failed_stage"], "")
        self.assertEqual(outcome["output_status"], "measured")
        self.assertEqual(outcome["source_units"][0]["status"], "translated")
        self.assertEqual(outcome["source_units"][0]["output_unit_ids"], [])
        self.assertEqual(
            outcome["source_units"][0]["output_relation_status"], "unavailable"
        )
        self.assertEqual(outcome["quality_status"], "incomplete")
        self.assertEqual(report["quality"]["failed_units"]["value"], 0)
        self.assertEqual(report["quality"]["status"], "incomplete")
        self.assertEqual(report["terminal_status"], "incomplete")
        self.assertEqual(export_block_reason, "page_quality_not_completed")

    def test_a_released_page_is_reloaded_from_disk(self) -> None:
        # 메모리 회수 뒤라도 폴백은 원본을 다시 읽어 반드시 파일을 남긴다.
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("011.png", failed="OCR", with_image=False)
        ctx.source_decoded_sha256 = decoded_image_sha256(
            np.zeros((8, 8, 3), dtype=np.uint8)
        )
        ctx.source_pixel_count = 64

        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(ctx.output_fallback_kind, "source-reloaded")
        self.assertTrue(ctx.output_path.endswith("011.png"))
        self.assertEqual(summary["fallbacks"][0]["source_unit_index"], 0)

    def test_the_fallback_reason_reaches_the_processing_summary(self) -> None:
        # 조용한 폴백은 조용한 누락만큼 나쁘다.
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("012.png", failed="OCR")

        processor._reconcile_page_outputs([ctx], export_settings={})

        summary = recorder.summaries["012.png"]
        self.assertEqual(summary["output_fallback_kind"], "source")
        self.assertEqual(summary["output_fallback_reason"], "OCR blew up")
        tags = [tag for tag, _payload in recorder.events]
        self.assertIn("page_output_fallback", tags)

    def test_an_unwritable_page_is_reported_not_swallowed(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder, export_fails={"020.png"})
        pages = [_page("020.png", failed="OCR"), _page("021.png")]
        pages[1].output_path = recorder.existing_output("021.png")

        summary = processor._reconcile_page_outputs(pages, export_settings={})

        self.assertEqual(summary["output_count"], 1)
        self.assertEqual(summary["missing"], ["020.png"])
        self.assertEqual(summary["missing_source_unit_indices"], [0])
        self.assertEqual(len(recorder.preflight_errors), 1)
        title, details = recorder.preflight_errors[0]
        self.assertIn("출력 페이지 수", title)
        self.assertIn("020.png", details)

    def test_a_fully_successful_batch_writes_nothing_extra(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        pages = [_page("030.png"), _page("031.png")]
        for ctx in pages:
            ctx.output_path = recorder.existing_output(ctx.image_name)

        summary = processor._reconcile_page_outputs(pages, export_settings={})

        self.assertEqual(recorder.exports, [])
        self.assertEqual(summary["fallback_count"], 0)
        self.assertEqual(summary["output_count"], 2)
        self.assertEqual(recorder.preflight_errors, [])

    def test_a_recorded_output_that_is_not_on_disk_is_rewritten(self) -> None:
        # 내부 기록만 믿으면 안 된다. 실측으로 366장 중 15장이 인페인팅까지
        # 끝나고도 렌더 결과가 기록되지 않은 채 조용히 빠졌다. 디스크에 있는
        # 파일이 유일한 진실이다.
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("050.png")
        ctx.output_path = str(self.out_dir / "never-written.png")

        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(recorder.exports, [("050.png", 0)])
        self.assertEqual(summary["output_count"], 1)
        self.assertTrue(ctx.output_path.endswith("050.png"))

    def test_a_zero_byte_recorded_output_is_rewritten(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("052.png")
        target = self.out_dir / "empty.png"
        target.touch()
        ctx.output_path = str(target)

        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(summary["output_count"], 1)
        self.assertEqual(recorder.exports, [("052.png", 0)])
        self.assertNotEqual(ctx.output_path, str(target))

    def test_a_corrupt_recorded_output_is_rewritten(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("053.png")
        target = self.out_dir / "corrupt.png"
        target.write_bytes(b"not an image")
        ctx.output_path = str(target)

        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(summary["output_count"], 1)
        self.assertEqual(recorder.exports, [("053.png", 0)])
        with Image.open(ctx.output_path) as image:
            self.assertEqual(image.getpixel((0, 0)), (4, 5, 6))

    def test_corrupt_fallback_does_not_count_as_output(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("054.png")
        corrupt = self.out_dir / "corrupt-fallback.png"
        corrupt.write_bytes(b"invalid")

        def invalid_fallback(*_args, **_kwargs) -> bool:
            ctx.output_path = str(corrupt)
            return True

        processor._write_fallback_export = invalid_fallback
        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(summary["output_count"], 0)
        self.assertEqual(summary["missing"], ["054.png"])
        self.assertEqual(ctx.output_path, "")
        self.assertEqual(len(recorder.preflight_errors), 1)

    def test_corrupt_fallback_never_publishes_success_to_ui(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("055.png")

        def corrupt_writer(*_args, **_kwargs):
            target = self.out_dir / "055.png"
            target.write_bytes(b"invalid image")
            return str(target), str(self.out_dir)

        processor._write_final_render_export = corrupt_writer
        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertEqual(summary["missing"], ["055.png"])
        self.assertNotIn("055.png", recorder.summaries)
        self.assertNotIn("page_output_fallback", [tag for tag, _ in recorder.events])

    def test_a_page_with_no_recorded_failure_states_the_real_cause(self) -> None:
        # 없는 실패를 지어내면 안 된다. 실패가 기록되지 않았는데 출력이 없으면
        # 원인은 다른 곳이다.
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("051.png")

        summary = processor._reconcile_page_outputs([ctx], export_settings={})

        cause = summary["fallbacks"][0]["cause"]
        self.assertEqual(cause, "no rendered output was recorded for it")
        self.assertNotIn("unknown", cause)

    def test_reconciliation_releases_the_pages_it_touched(self) -> None:
        recorder = self._recorder()
        processor = _processor(recorder)
        ctx = _page("040.png", failed="OCR")
        ctx.inpaint_input_img = np.zeros((8, 8, 3), dtype=np.uint8)

        processor._reconcile_page_outputs([ctx], export_settings={})

        self.assertIsNone(ctx.image)
        self.assertIsNone(ctx.inpaint_input_img)


class NoTextPageRenderTests(unittest.TestCase):
    def test_a_no_text_page_still_submits_a_render(self) -> None:
        # OCR 후 유효 텍스트가 없다고 판정된 페이지는 인페인팅을 건너뛴다. 그런데
        # 렌더 제출까지 건너뛰는 바람에 정상 경로로 파일을 남기지 못했고, 실측
        # 366장에서 15장이 배치 끝 폴백으로만 저장됐다. 글자가 없으면 렌더할
        # 텍스트가 없을 뿐, 페이지는 그대로 내보내야 한다.
        source = inspect.getsource(StageBatchedProcessor._inpaint_pages)
        branch = source.index('skip_reason="no_text_detected"')
        submit = source.index("_submit_or_inline_render", branch)
        following_continue = source.index("continue", branch)

        self.assertLess(submit, following_continue)


class BatchProcessWiringTests(unittest.TestCase):
    def test_batch_process_reconciles_before_reporting_completion(self) -> None:
        # 정합성 검사는 배치를 완료로 표시하기 전에 끝나야 한다. 그래야 누락이
        # 성공으로 보고되지 않는다.
        import inspect

        source = inspect.getsource(StageBatchedProcessor._batch_process_owned)
        reconcile = source.index("_reconcile_page_outputs")
        # 앞쪽의 `batch_completed = True` 는 벤치마크 전용 stage-ceiling 분기다.
        # 그 경로는 렌더 자체를 돌지 않으므로 맞출 출력이 없다.
        completed = source.rindex("batch_completed = True")
        done = source.rindex('"batch_run_done"')
        self.assertLess(reconcile, done)
        self.assertLess(done, completed)


if __name__ == "__main__":
    unittest.main()
