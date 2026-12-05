"""Phase 3a 렌더 워커(`pipeline/render_worker.py`)의 순수성·취소 검증.

렌더 워커는 순수 함수여야 한다: 여기 있는 모든 테스트는 `main_page`,
`StageBatchedProcessor`, Qt 시그널을 전혀 참조하지 않고 `run_render_job`을
직접 호출한다. 그 자체가 순수성 계약의 증거다.
"""

from __future__ import annotations

import errno
import os
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtCore, QtWidgets

import imkit as imk

from app.projects.stage_checkpoints import decoded_image_sha256
from modules.rendering.render import TextRenderingSettings
from modules.utils.exceptions import OperationCancelledError
from modules.utils.textblock import TextBlock
from pipeline.render_pool import QtRenderPool
from pipeline.render_worker import RenderJobInput, run_render_job
from pipeline.stage_batched_processor import StageBatchedProcessor, StagePageContext


def _nonuniform_image(height: int = 48, width: int = 72) -> np.ndarray:
    """검은 이미지로는 잡을 수 없는 회귀가 있다.

    렌더 워커가 아무것도 그리지 않고 조용히 성공하면 결과는 통째로 검정이 된다.
    입력이 `np.zeros` 면 그 실패와 정상 동작이 구분되지 않으므로, 픽셀마다
    값이 다른 이미지를 쓴다.
    """
    ys, xs = np.mgrid[0:height, 0:width]
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = (ys * 5 + 40) % 256
    image[:, :, 1] = (xs * 3 + 90) % 256
    image[:, :, 2] = ((ys + xs) * 7 + 20) % 256
    return np.ascontiguousarray(image)


def _render_settings(**overrides) -> TextRenderingSettings:
    defaults = dict(
        alignment_id=1,
        vertical_alignment_id=1,
        font_family="Arial",
        min_font_size=5,
        max_font_size=40,
        color="#000000",
        force_font_color=False,
        smart_global_apply_all=False,
        upper_case=False,
        outline=False,
        outline_color="#FFFFFF",
        outline_width="0",
        bold=False,
        italic=False,
        underline=False,
        line_spacing="1.0",
        direction=QtCore.Qt.LayoutDirection.LeftToRight,
    )
    defaults.update(overrides)
    return TextRenderingSettings(**defaults)


def _job(tmp_path: str, **overrides) -> RenderJobInput:
    defaults = dict(
        image_path="page.png",
        image=np.zeros((40, 60, 3), dtype=np.uint8),
        inpaint_input_img=np.zeros((40, 60, 3), dtype=np.uint8),
        mask=np.zeros((40, 60), dtype=np.uint8),
        patches=[],
        blk_list=[],
        translation_blocks=[],
        no_text_detected=False,
        trg_lng_cd="ko",
        render_settings=_render_settings(),
        strict_render_symbols=False,
        alignment=QtCore.Qt.AlignmentFlag.AlignCenter,
        vertical_alignment="center",
        viewer_state={},
        output_path=os.path.join(tmp_path, "out.png"),
        output_format="png",
        is_cancelled=lambda: False,
    )
    defaults.update(overrides)
    return RenderJobInput(**defaults)


class RenderWorkerPurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # ImageSaveRenderer 가 QGraphicsScene/QPainter 를 쓰므로 QApplication 은
        # 필요하다 — 하지만 main_page 나 그 어떤 GUI 컨트롤러도 필요 없다는 것이
        # 이 파일의 검증 대상이다.
        cls._app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_cancelled_before_start_raises_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(tmp_dir, is_cancelled=lambda: True)
            with self.assertRaises(OperationCancelledError):
                run_render_job(job)
            self.assertFalse(os.path.exists(job.output_path))

    def test_empty_block_list_writes_output_with_no_main_page(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(tmp_dir)

            result = run_render_job(job)

            self.assertTrue(os.path.exists(job.output_path))
            self.assertEqual(result.final_output_path, job.output_path)
            self.assertEqual(result.viewer_state["text_items_state"], [])
            self.assertEqual(result.blk_rendered_events, [])
            self.assertFalse(result.restore_applied)

    def test_no_text_detected_skips_format_and_area_resolution(self) -> None:
        called = {"format": False, "area": False}

        def fake_format_translations(*_args, **_kwargs):
            called["format"] = True

        def fake_get_best_render_area(*_args, **_kwargs):
            called["area"] = True

        with tempfile.TemporaryDirectory() as tmp_dir, mock.patch(
            "pipeline.render_worker.format_translations",
            side_effect=fake_format_translations,
        ), mock.patch(
            "pipeline.render_worker.get_best_render_area",
            side_effect=fake_get_best_render_area,
        ):
            job = _job(tmp_dir, no_text_detected=True)
            run_render_job(job)

        self.assertFalse(called["format"])
        self.assertFalse(called["area"])

    def test_reloaded_source_produces_the_same_render_pixels(self) -> None:
        source = _nonuniform_image()
        original = source.copy()
        reloaded_source = source.copy()
        processor = StageBatchedProcessor.__new__(StageBatchedProcessor)
        processor._released_page_buffer_bytes = 0
        processor.main_page = mock.Mock()
        processor.main_page.image_ctrl.load_image.return_value = reloaded_source
        ctx = StagePageContext(
            image_path="example_source.png",
            image_name="example_source.png",
            source_lang="Japanese",
            target_lang="Korean",
            image=source.copy(),
            source_decoded_sha256=decoded_image_sha256(source),
            source_pixel_count=source.shape[0] * source.shape[1],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            retained_job = _job(
                tmp_dir,
                image=ctx.image.copy(),
                inpaint_input_img=ctx.image.copy(),
                no_text_detected=True,
                output_path=os.path.join(tmp_dir, "retained.png"),
            )
            processor._release_source_image(ctx)
            reloaded = processor._ensure_source_image(ctx)
            reloaded_job = _job(
                tmp_dir,
                image=reloaded,
                inpaint_input_img=reloaded.copy(),
                no_text_detected=True,
                output_path=os.path.join(tmp_dir, "reloaded.png"),
            )

            retained_result = run_render_job(retained_job)
            reloaded_result = run_render_job(reloaded_job)

            retained_pixels = imk.read_image(retained_result.final_output_path)
            reloaded_pixels = imk.read_image(reloaded_result.final_output_path)

        np.testing.assert_array_equal(retained_pixels, reloaded_pixels)
        np.testing.assert_array_equal(reloaded, original)
        np.testing.assert_array_equal(source, original)

    def test_translate_inpaint_block_produces_text_item_and_render_event(self) -> None:
        block = TextBlock(
            text_bbox=np.array([5, 5, 40, 20], dtype=np.int32),
            text_class="text_bubble",
            text="hello",
            translation="hello",
            block_id="stable",
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(
                tmp_dir,
                blk_list=[block],
                translation_blocks=[block],
                trg_lng_cd="ko",
            )

            result = run_render_job(job)

            self.assertTrue(os.path.exists(job.output_path))
            self.assertEqual(len(result.viewer_state["text_items_state"]), 1)
            self.assertEqual(len(result.blk_rendered_events), 1)
            translation, _font_size, rendered_block = result.blk_rendered_events[0]
            self.assertEqual(translation.strip().lower(), "hello")
            self.assertIs(rendered_block, block)

    def test_worker_thread_output_matches_main_thread_pixel_for_pixel(self) -> None:
        """렌더 워커는 Qt 스레드에서 돌아야 한다 (회귀 가드).

        `QGraphicsScene` 은 Qt 이벤트 디스패처가 있는 스레드를 요구한다.
        `concurrent.futures.ThreadPoolExecutor` 가 만드는 plain Python 스레드
        에서는 `addItem()` 의 지연 처리가 끝나지 않아 `scene.render()` 가
        아무것도 그리지 않고 **조용히 성공**하고, 산출물이 통째로 검정이 된다
        (예외도 Qt 경고도 없다). 그래서 결과를 파일 존재 여부가 아니라
        메인 스레드 렌더와의 픽셀 일치로 확인한다.
        """
        image = _nonuniform_image()

        with tempfile.TemporaryDirectory() as tmp_dir:
            inline_job = _job(
                tmp_dir,
                image=image,
                inpaint_input_img=image.copy(),
                mask=np.zeros(image.shape[:2], dtype=np.uint8),
                output_path=os.path.join(tmp_dir, "inline.png"),
            )
            inline_result = run_render_job(inline_job)

            worker_job = _job(
                tmp_dir,
                image=image,
                inpaint_input_img=image.copy(),
                mask=np.zeros(image.shape[:2], dtype=np.uint8),
                output_path=os.path.join(tmp_dir, "worker.png"),
            )
            pool = QtRenderPool(max_workers=1)
            try:
                worker_result = pool.submit(run_render_job, worker_job).result(timeout=120)
            finally:
                pool.shutdown(wait=True)

            inline_pixels = imk.read_image(inline_result.final_output_path)
            worker_pixels = imk.read_image(worker_result.final_output_path)

            # 렌더가 통째로 비어 있으면(검정) 잡는다.
            self.assertGreater(int(inline_pixels.astype(np.int64).sum()), 0)
            self.assertGreater(int(worker_pixels.astype(np.int64).sum()), 0)
            self.assertTrue(
                np.array_equal(inline_pixels, worker_pixels),
                "렌더 워커 산출물이 메인 스레드 산출물과 다르다",
            )

    def test_render_pool_propagates_worker_exception_to_future(self) -> None:
        pool = QtRenderPool(max_workers=1)

        def boom(_job):
            raise RuntimeError("render exploded")

        try:
            future = pool.submit(boom, None)
            with self.assertRaisesRegex(RuntimeError, "render exploded"):
                future.result(timeout=120)
        finally:
            pool.shutdown(wait=True)

    def test_cancellation_mid_run_aborts_before_rasterize(self) -> None:
        calls = {"n": 0}

        def is_cancelled() -> bool:
            # 첫 두 번(시작, format_translations 뒤)은 통과시키고 rasterize
            # 직전에 취소되게 한다.
            calls["n"] += 1
            return calls["n"] >= 3

        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(tmp_dir, is_cancelled=is_cancelled)
            with self.assertRaises(OperationCancelledError):
                run_render_job(job)
            self.assertFalse(os.path.exists(job.output_path))

    def test_cancellation_during_rasterize_does_not_publish_output(self) -> None:
        cancelled = {"value": False}

        def render_and_cancel() -> np.ndarray:
            cancelled["value"] = True
            return _nonuniform_image(40, 60)

        with (
            tempfile.TemporaryDirectory() as tmp_dir,
            mock.patch(
                "pipeline.render_worker.ImageSaveRenderer.render_to_image",
                side_effect=render_and_cancel,
            ),
        ):
            job = _job(tmp_dir, is_cancelled=lambda: cancelled["value"])

            raised_cancelled = False
            try:
                run_render_job(job)
            except OperationCancelledError:
                raised_cancelled = True

            self.assertFalse(
                os.path.exists(job.output_path), "cancelled render published its output"
            )
            self.assertTrue(raised_cancelled, "cancelled render completed without raising")

    def test_cancellation_during_encode_preserves_existing_output(self) -> None:
        cancelled = {"value": False}

        def encode_and_cancel(path: str, *_args, **_kwargs) -> None:
            with open(path, "wb") as output:
                output.write(b"partial synthetic image")
            cancelled["value"] = True

        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(tmp_dir)
            previous_output = b"previous valid output"
            with open(job.output_path, "wb") as output:
                output.write(previous_output)

            with mock.patch(
                "modules.utils.automatic_output.Image.Image.save",
                side_effect=encode_and_cancel,
            ):
                with self.assertRaises(OperationCancelledError):
                    run_render_job(_job(tmp_dir, is_cancelled=lambda: cancelled["value"]))

            with open(job.output_path, "rb") as output:
                self.assertEqual(output.read(), previous_output)
            self.assertEqual(os.listdir(tmp_dir), [os.path.basename(job.output_path)])

    def test_partial_encode_failure_preserves_existing_output(self) -> None:
        def write_partial_then_fail(path: str, *_args, **_kwargs) -> None:
            with open(path, "wb") as output:
                output.write(b"partial synthetic image")
            raise OSError(errno.ENOSPC, "synthetic disk full")

        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(tmp_dir)
            previous_output = b"previous valid output"
            with open(job.output_path, "wb") as output:
                output.write(previous_output)

            with mock.patch(
                "modules.utils.automatic_output.Image.Image.save",
                side_effect=write_partial_then_fail,
            ):
                with self.assertRaises(OSError) as raised:
                    run_render_job(job)

            self.assertEqual(raised.exception.errno, errno.ENOSPC)
            with open(job.output_path, "rb") as output:
                self.assertEqual(output.read(), previous_output)
            self.assertEqual(os.listdir(tmp_dir), [os.path.basename(job.output_path)])

    def test_cancellation_racing_with_publication_observes_replace_boundary(self) -> None:
        cancelled = {"value": False}
        replace = os.replace

        def cancel_during_replace(source: str, destination: str) -> None:
            cancelled["value"] = True
            replace(source, destination)

        with tempfile.TemporaryDirectory() as tmp_dir:
            job = _job(tmp_dir, is_cancelled=lambda: cancelled["value"])
            with mock.patch("pipeline.render_worker.os.replace", side_effect=cancel_during_replace):
                result = run_render_job(job)

            self.assertTrue(cancelled["value"])
            self.assertEqual(result.final_output_path, job.output_path)
            self.assertTrue(os.path.isfile(job.output_path))
            self.assertEqual(os.listdir(tmp_dir), [os.path.basename(job.output_path)])

    def test_long_output_name_uses_bounded_staging_name(self) -> None:
        output_name = f"{'r' * 244}.png"
        staged_paths = []
        staged_formats = []
        published = []

        def write_stage(path: str, _image: np.ndarray, output_format: str) -> str:
            staged_paths.append(path)
            staged_formats.append(output_format)
            with open(path, "wb") as output:
                output.write(b"synthetic encoded image")
            return path

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = os.path.join(tmp_dir, output_name)
            job = _job(tmp_dir, output_path=output_path)
            with (
                mock.patch(
                    "pipeline.render_worker.write_image_with_format",
                    side_effect=write_stage,
                ),
                mock.patch(
                    "pipeline.render_worker.os.replace",
                    side_effect=lambda source, destination: published.append(
                        (source, destination)
                    ),
                ),
            ):
                result = run_render_job(job)

            self.assertEqual(result.final_output_path, output_path)
            self.assertEqual(staged_formats, ["png"])
            self.assertEqual(published, [(staged_paths[0], output_path)])
            staged_name = os.path.basename(staged_paths[0])
            self.assertTrue(staged_name.startswith(".render-"))
            self.assertTrue(staged_name.endswith(".png"))
            self.assertLess(len(staged_name), 64)
            self.assertFalse(os.path.exists(staged_paths[0]))
            self.assertEqual(os.listdir(tmp_dir), [])


if __name__ == "__main__":
    unittest.main()
