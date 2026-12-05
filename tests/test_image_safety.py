from __future__ import annotations

import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from modules.utils import image_safety


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + kind
        + payload
        + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
    )


def _write_header_only_png(path: Path, width: int, height: int) -> None:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IEND", b"")
    )


class ImageSafetyTests(unittest.TestCase):
    def setUp(self) -> None:
        image_safety._inspect_cached.cache_clear()

    def test_one_hundred_million_pixel_page_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir, "page.png")
            _write_header_only_png(path, 10_000, 10_000)
            self.assertEqual(image_safety.inspect_image_dimensions(path), (10_000, 10_000))

    def test_two_hundred_million_pixel_boundary_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir, "page.png")
            _write_header_only_png(path, 10_000, 20_000)
            self.assertEqual(image_safety.inspect_image_dimensions(path), (10_000, 20_000))

    def test_page_above_two_hundred_million_pixels_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir, "page.png")
            _write_header_only_png(path, 10_001, 20_000)
            with self.assertRaises(image_safety.ImageResourceLimitError):
                image_safety.inspect_image_dimensions(path)

    def test_aggregate_size_does_not_create_a_workflow_signal(self) -> None:
        resources = [
            (f"page-{index}.png", 2_400, 1_700)
            for index in range(93)
        ]
        plan = image_safety.build_image_resource_plan(
            resources,
            available_memory_bytes=8 * 1024**3,
        )

        self.assertIsInstance(plan, image_safety.ImageResourcePlan)
        self.assertEqual(plan.page_count, 93)
        self.assertEqual(plan.largest_pixels, 4_080_000)
        self.assertEqual(plan.largest_page_peak_bytes, 61_200_000)
        self.assertTrue(plan.hard_cap_passed)
        self.assertFalse(hasattr(plan, "streaming"))

    def test_single_page_above_available_ram_threshold_is_rejected(self) -> None:
        with self.assertRaises(image_safety.ImageResourceLimitError):
            image_safety.build_image_resource_plan(
                [("page.png", 10_000, 10_000)],
                available_memory_bytes=2_000_000_000,
            )

    def test_windows_memory_snapshot_tracks_physical_and_commit_headroom(self) -> None:
        with mock.patch.object(image_safety.os, "name", "nt"), mock.patch.object(
            image_safety.psutil,
            "virtual_memory",
            return_value=SimpleNamespace(available=12, total=32),
        ), mock.patch.object(
            image_safety,
            "_windows_commit_memory",
            return_value=(24, 48),
        ) as commit_memory, mock.patch.object(
            image_safety,
            "_cgroup_memory",
        ) as cgroup_memory:
            snapshot = image_safety.host_memory_snapshot()

        self.assertEqual(snapshot.physical_available_bytes, 12)
        self.assertEqual(snapshot.physical_total_bytes, 32)
        self.assertEqual(snapshot.commit_available_bytes, 24)
        self.assertEqual(snapshot.commit_limit_bytes, 48)
        self.assertEqual(snapshot.admission_available_bytes, 12)
        commit_memory.assert_called_once_with()
        cgroup_memory.assert_not_called()

    def test_memory_pressure_uses_the_tightest_measured_limit(self) -> None:
        assessment = image_safety.classify_memory_pressure(
            image_safety.HostMemorySnapshot(
                physical_available_bytes=8_000,
                physical_total_bytes=16_000,
                commit_available_bytes=5_000,
                commit_limit_bytes=20_000,
                cgroup_available_bytes=7_000,
                cgroup_limit_bytes=10_000,
            ),
            required_bytes=6_000,
        )

        self.assertEqual(assessment.pressure, "insufficient")
        self.assertEqual(assessment.available_bytes, 5_000)
        self.assertEqual(assessment.limiting_resource, "commit")

    def test_memory_error_classifier_distinguishes_host_and_cuda(self) -> None:
        win_error = OSError("commit limit")
        win_error.winerror = 1455

        self.assertEqual(image_safety.classify_memory_error(MemoryError()), "host")
        self.assertEqual(image_safety.classify_memory_error(win_error), "host")
        self.assertEqual(
            image_safety.classify_memory_error(
                RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")
            ),
            "cuda",
        )
        self.assertEqual(
            image_safety.classify_memory_error(
                RuntimeError("DefaultCPUAllocator: can't allocate memory")
            ),
            "host",
        )
        self.assertIsNone(image_safety.classify_memory_error(RuntimeError("unrelated")))

    def test_host_memory_wait_retries_with_bounded_backoff(self) -> None:
        snapshots = iter(
            (
                image_safety.HostMemorySnapshot(available, 8_000)
                for available in (500, 2_000)
            )
        )
        with mock.patch.object(
            image_safety,
            "host_memory_snapshot",
            side_effect=lambda: next(snapshots),
        ), mock.patch.object(image_safety.time, "sleep") as sleep:
            result = image_safety.wait_for_host_memory_headroom(
                1_000,
                timeout_seconds=5,
            )

        self.assertTrue(result.ready)
        self.assertEqual(result.checks, 2)
        self.assertGreaterEqual(result.waited_seconds, 0)
        sleep.assert_called_once_with(mock.ANY)

    def test_host_memory_wait_propagates_cancellation(self) -> None:
        with self.assertRaises(image_safety.OperationCancelledError):
            image_safety.wait_for_host_memory_headroom(
                1,
                cancel_checker=lambda: True,
            )
