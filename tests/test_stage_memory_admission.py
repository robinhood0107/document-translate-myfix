from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from modules.utils.image_safety import HostMemorySnapshot
from pipeline.render_worker import run_render_job
from pipeline.stage_batched_processor import (
    StageBatchedProcessor,
    StagePageContext,
    _PendingRenderJob,
    _StageHostMemoryRetryExhaustedError,
)


def _page() -> StagePageContext:
    return StagePageContext(
        image_path="example_source_page.png",
        image_name="example_source_page.png",
        source_lang="Japanese",
        target_lang="Korean",
        source_pixel_count=100,
        source_decoded_sha256="a" * 64,
    )


def _processor() -> StageBatchedProcessor:
    processor = object.__new__(StageBatchedProcessor)
    processor._pending_render_jobs = []
    processor._released_page_buffer_bytes = 0
    processor._raise_if_cancelled = mock.Mock()
    processor._drain_render_futures = mock.Mock()
    processor._wait_for_page_headroom = mock.Mock()
    return processor


class StageMemoryAdmissionTests(unittest.TestCase):
    def test_predecode_peak_uses_existing_image_safety_dimensions(self) -> None:
        processor = _processor()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "page.png"
            Image.new("RGB", (2, 3)).save(path)
            page = _page()
            page.image_path = str(path)
            page.source_pixel_count = 0

            self.assertEqual(processor._source_page_peak_bytes(page), 129)
            self.assertEqual(page.source_pixel_count, 6)

    def test_predecode_admission_counts_and_drains_render_owners(self) -> None:
        processor = _processor()
        pending = SimpleNamespace(buffer_bytes=2_000_000)
        processor._pending_render_jobs = [pending]
        processor._drain_render_futures.side_effect = lambda **_kwargs: processor._pending_render_jobs.clear()
        snapshots = iter(
            (
                HostMemorySnapshot(1_000_000, 16_000_000, 1_000_000, 16_000_000),
                HostMemorySnapshot(10_000_000, 16_000_000, 10_000_000, 16_000_000),
                HostMemorySnapshot(10_000_000, 16_000_000, 10_000_000, 16_000_000),
            )
        )

        with mock.patch(
            "pipeline.stage_batched_processor.host_memory_snapshot",
            side_effect=lambda: next(snapshots),
        ):
            processor._admit_source_image(_page())
            processor._admit_source_image(_page())

        processor._drain_render_futures.assert_called_once_with(block=True)
        processor._wait_for_page_headroom.assert_not_called()
        self.assertEqual(processor._host_memory_admission_count, 2)
        self.assertEqual(processor._host_memory_admission_probe_count, 3)
        self.assertEqual(processor._host_memory_render_owner_count_peak, 1)
        self.assertEqual(processor._host_memory_render_owner_bytes_considered, 2_000_000)
        required_bytes = processor._source_page_peak_bytes(_page())
        self.assertEqual(
            processor._host_memory_estimated_peak_bytes,
            required_bytes + 2_000_000,
        )
        self.assertNotEqual(
            processor._host_memory_estimated_peak_bytes,
            2 * required_bytes,
        )

    def test_host_allocation_failure_releases_and_retries_the_same_unit_once(self) -> None:
        processor = _processor()
        page = _page()
        page.image = np.zeros((10, 10, 3), dtype=np.uint8)
        calls = 0

        def operation():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise MemoryError("synthetic host allocation failure")
            self.assertIsNone(page.image)
            page.image = np.zeros((10, 10, 3), dtype=np.uint8)
            return "completed"

        self.assertEqual(
            processor._run_with_host_memory_retry(page, "test forward", operation),
            "completed",
        )
        self.assertEqual(calls, 2)
        self.assertEqual(processor._host_memory_retry_count, 1)
        self.assertEqual(processor._released_page_buffer_bytes, 300)
        processor._wait_for_page_headroom.assert_called_once()

    def test_exhaustion_is_typed_and_nested_wrappers_do_not_retry_again(self) -> None:
        processor = _processor()
        page = _page()
        calls = 0

        def operation():
            nonlocal calls
            calls += 1
            raise MemoryError(f"synthetic host failure {calls}")

        with self.assertRaises(_StageHostMemoryRetryExhaustedError) as caught:
            processor._run_with_host_memory_retry(page, "test forward", operation)
        self.assertIn("initial failure", str(caught.exception))
        with self.assertRaises(_StageHostMemoryRetryExhaustedError):
            processor._run_with_host_memory_retry(
                page,
                "outer stage",
                lambda: (_ for _ in ()).throw(caught.exception),
            )
        self.assertEqual(calls, 2)

    def test_cuda_allocation_error_is_not_host_retried(self) -> None:
        processor = _processor()
        operation = mock.Mock(side_effect=RuntimeError("CUDA out of memory"))

        with self.assertRaisesRegex(RuntimeError, "CUDA out of memory"):
            processor._run_with_host_memory_retry(_page(), "test forward", operation)

        operation.assert_called_once()
        processor._wait_for_page_headroom.assert_not_called()

    def test_render_memory_error_retries_only_when_atomic_output_is_absent(self) -> None:
        processor = _processor()
        result = SimpleNamespace(final_output_path="example_rendered_page.png")
        retry_future: Future = Future()
        retry_future.set_result(result)
        executor = SimpleNamespace(submit=mock.Mock(return_value=retry_future))
        processor._ensure_render_executor = mock.Mock(return_value=executor)
        processor._source_page_peak_bytes = mock.Mock(return_value=10_000)
        processor._finish_render_page_bookkeeping = mock.Mock()
        first_future: Future = Future()
        first_future.set_exception(MemoryError("synthetic render allocation failure"))
        render_job = SimpleNamespace(output_path="unused-output.png")
        pending = _PendingRenderJob(
            future=first_future,
            ctx=_page(),
            buffer_bytes=1_000,
            index=0,
            total_images=1,
            file_on_display=False,
            output_root="example-output-root",
            started_monotonic=0.0,
            render_job=render_job,
        )
        processor._pending_render_jobs = [pending]
        processor._pending_render_memory_retries = []
        processor._drain_render_futures = StageBatchedProcessor._drain_render_futures.__get__(
            processor
        )

        processor._drain_render_futures(block=True)

        executor.submit.assert_called_once()
        self.assertEqual(pending.retry_count, 1)
        processor._finish_render_page_bookkeeping.assert_called_once_with(
            pending,
            result=result,
            exc=None,
        )

    def test_done_render_futures_drain_before_retry_without_double_bookkeeping(
        self,
    ) -> None:
        processor = _processor()
        first_failure: Future = Future()
        first_failure.set_exception(MemoryError("synthetic render allocation failure"))
        second_result = SimpleNamespace(final_output_path="example_second_output.png")
        second_success: Future = Future()
        second_success.set_result(second_result)
        first_retry_result = SimpleNamespace(final_output_path="example_first_output.png")
        first_retry: Future = Future()
        first_retry.set_result(first_retry_result)
        executor = SimpleNamespace(submit=mock.Mock(return_value=first_retry))
        processor._ensure_render_executor = mock.Mock(return_value=executor)
        processor._source_page_peak_bytes = mock.Mock(return_value=10_000)
        processor._finish_render_page_bookkeeping = mock.Mock()
        processor._pending_render_memory_retries = []
        processor._drain_render_futures = StageBatchedProcessor._drain_render_futures.__get__(
            processor
        )
        first_job = SimpleNamespace(output_path="unused-first-output.png")
        second_job = SimpleNamespace(output_path="unused-second-output.png")
        first_pending = _PendingRenderJob(
            future=first_failure,
            ctx=_page(),
            buffer_bytes=1_000,
            index=0,
            total_images=2,
            file_on_display=False,
            output_root="example-output-root",
            started_monotonic=0.0,
            render_job=first_job,
        )
        second_pending = _PendingRenderJob(
            future=second_success,
            ctx=_page(),
            buffer_bytes=1_000,
            index=1,
            total_images=2,
            file_on_display=False,
            output_root="example-output-root",
            started_monotonic=0.0,
            render_job=second_job,
        )
        processor._pending_render_jobs = [first_pending, second_pending]

        processor._drain_render_futures(block=True)

        self.assertEqual(processor._pending_render_jobs, [])
        self.assertEqual(processor._pending_render_memory_retries, [])
        executor.submit.assert_called_once_with(run_render_job, first_job)
        calls = processor._finish_render_page_bookkeeping.call_args_list
        self.assertCountEqual(
            [id(call.args[0]) for call in calls],
            [id(first_pending), id(second_pending)],
        )
        self.assertEqual(
            {
                id(call.args[0]): call.kwargs["result"]
                for call in calls
            },
            {
                id(first_pending): first_retry_result,
                id(second_pending): second_result,
            },
        )
        self.assertEqual(processor._finish_render_page_bookkeeping.call_count, 2)

    def test_render_memory_error_does_not_overwrite_an_existing_output(self) -> None:
        processor = _processor()
        processor._finish_render_page_bookkeeping = mock.Mock()
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "page.png"
            output_path.write_bytes(b"already published")
            first_future: Future = Future()
            first_future.set_exception(MemoryError("synthetic render allocation failure"))
            pending = _PendingRenderJob(
                future=first_future,
                ctx=_page(),
                buffer_bytes=1_000,
                index=0,
                total_images=1,
                file_on_display=False,
                output_root="example-output-root",
                started_monotonic=0.0,
                render_job=SimpleNamespace(output_path=str(output_path)),
            )

            processor._resolve_render_future(pending)

        self.assertEqual(pending.retry_count, 0)
        processor._finish_render_page_bookkeeping.assert_called_once()
        self.assertIsNotNone(
            processor._finish_render_page_bookkeeping.call_args.kwargs["exc"]
        )


if __name__ == "__main__":
    unittest.main()
