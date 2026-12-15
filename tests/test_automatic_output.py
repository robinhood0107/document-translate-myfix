from __future__ import annotations

import errno
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules.utils import automatic_output
from modules.utils.automatic_output import (
    OUTPUT_ARCHIVE_FORMAT_CBZ,
    OUTPUT_ARCHIVE_FORMAT_ZIP,
    OUTPUT_IMAGE_FORMAT_JPG,
    OUTPUT_IMAGE_FORMAT_PNG,
    OUTPUT_IMAGE_FORMAT_SAME,
    OUTPUT_IMAGE_FORMAT_WEBP,
    OUTPUT_TARGET_ARCHIVE,
    build_archive_file_name,
    build_archive_page_file_name,
    build_translated_archive_file_name,
    build_series_output_dir,
    build_output_file_name,
    default_global_output_settings,
    estimate_archive_options_for_pages,
    format_estimate_ratio_text,
    format_estimate_seconds_text,
    format_estimate_size_text,
    resolve_automatic_output_settings,
    resolve_forced_archive_output_path,
    reserve_unique_dir,
    reserve_unique_path,
    resolve_series_folder_name,
    sanitize_series_folder_name,
    write_archive_image,
    write_output_image,
)
from modules.utils.archives import make as make_archive
from modules.utils.exceptions import OperationCancelledError


class AtomicImageTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name) / "page.png"

    def save(self, size=24, source="page.png", requested=OUTPUT_IMAGE_FORMAT_SAME):
        return write_output_image(
            str(self.target),
            np.zeros((size, 32, 3), dtype=np.uint8),
            source_path=source,
            resolved_settings={"resolved_automatic_output_image_format": requested},
        )

    def test_pillow_io_errors_leave_the_name_free_for_retry(self):
        for fault, size, expected in (
            ("write-close", 2048, ["short", "write", "close"]),
            ("flush-repeat", 24, ["short", "flush", "close-reflush"]),
            ("close", 24, ["close"]),
        ):
            events = []
            closing = False

            class Raw(io.FileIO):
                def write(raw, data):
                    if fault == "flush-repeat" or (fault == "write-close" and len(data) > 16384):
                        if not events:
                            events.append("short")
                            return super().write(data[:64])
                        if fault == "flush-repeat":
                            events.append("close-reflush" if closing else "flush")
                        else:
                            events.append("write")
                        raise OSError(errno.ENOSPC, "disk full")
                    return super().write(data)

                def close(raw):
                    if raw.closed:
                        return
                    super().close()
                    if fault != "flush-repeat":
                        events.append("close")
                        raise OSError(errno.ENOSPC, "close failed")

            class Stream(io.BufferedRandom):
                def close(stream):
                    nonlocal closing
                    closing = True
                    super().close()

            def open_image(fd, mode, *, closefd):
                return Stream(Raw(fd, mode, closefd=closefd), buffer_size=8192)

            with self.subTest(fault=fault):
                with patch.object(os, "fdopen", open_image), self.assertRaises(OSError) as caught:
                    self.save(size)
                self.assertEqual(caught.exception.errno, errno.ENOSPC)
                if fault != "close":
                    self.assertEqual(caught.exception.strerror, "disk full")
                    self.assertIn("Could not close", str(caught.exception.__notes__))
                self.assertEqual(events, expected)
                self.assertEqual(list(self.target.parent.iterdir()), [])
                self.assertEqual(self.save(), str(self.target))
                with Image.open(self.target) as saved:
                    saved.load()
                    self.assertEqual(saved.size, (32, 24))
                self.target.unlink()

    def test_replaced_stage_is_never_written_published_or_cleaned(self):
        create = tempfile.mkstemp
        encode = automatic_output._encode_image
        for platform in dict.fromkeys((os.name, "posix")):
            for phase in ("created", "encoded", "failed"):
                with self.subTest(platform=platform, phase=phase), tempfile.TemporaryDirectory() as root:
                    self.target = Path(root) / "page.png"
                    foreign = Path(root) / "foreign.tmp"
                    foreign.write_bytes(b"another owner")
                    original = foreign.stat()
                    failure = OSError(errno.ENOSPC, "encoder failed")

                    def create_stage(**kwargs):
                        fd, path = create(**kwargs)
                        # Windows locks the open file. Model the same name/handle
                        # mismatch at creation by returning the foreign name.
                        return fd, str(foreign) if phase == "created" else path

                    def write(stream, image, fmt):
                        self.assertIsInstance(stream.fileno(), int)
                        encode(stream, image, fmt)
                        if phase == "failed":
                            raise failure

                    def close(fd):
                        os.close(fd)
                        if phase != "created":
                            (staged,) = self.target.parent.glob(".image-*.tmp")
                            staged.rename(Path(root) / "moved")
                            foreign.rename(staged)

                    with (
                        patch.object(automatic_output, "os", wraps=os) as ops,
                        patch.object(tempfile, "mkstemp", create_stage),
                        patch.object(automatic_output, "_encode_image", write),
                        self.assertRaises(OSError) as caught,
                    ):
                        ops.name = platform
                        ops.path = os.path
                        ops.close.side_effect = close
                        self.save()
                    if phase == "failed":
                        self.assertIs(caught.exception, failure)
                    else:
                        self.assertIn("identity changed", str(caught.exception))
                    self.assertFalse(self.target.exists())
                    (replacement,) = (
                        p for p in Path(root).iterdir() if os.path.samestat(original, p.stat())
                    )
                    self.assertEqual(replacement.read_bytes(), b"another owner")
                    ops.rename.assert_not_called()
                    ops.link.assert_not_called()
                    ops.unlink.assert_not_called()

    def test_link_cleanup_leaves_replacement_intact(self):
        def publish(staged, destination):
            os.link(staged, destination)
            os.unlink(staged)
            Path(staged).write_bytes(b"another owner")

        with patch.object(automatic_output, "os", wraps=os) as ops:
            ops.name = "posix"
            ops.path = os.path
            ops.link.side_effect = publish
            with self.assertLogs(automatic_output.__name__, level="WARNING"):
                self.assertEqual(self.save(), str(self.target))
            ops.unlink.assert_not_called()
        (replacement,) = self.target.parent.glob(".image-*.tmp")
        self.assertEqual(replacement.read_bytes(), b"another owner")
        with Image.open(self.target) as saved:
            saved.load()

    def test_publication_race_preserves_both_existing_files(self):
        self.target.write_bytes(b"completed")
        for platform in dict.fromkeys((os.name, "posix")):
            with self.subTest(platform=platform), patch.object(automatic_output, "os", wraps=os) as ops:
                ops.name = platform
                ops.path = os.path
                publish = os.rename if platform == "nt" else os.link
                competitor = self.target.with_name("page_001.png")

                def race(staged, destination):
                    self.assertEqual(Path(staged).parent, self.target.parent)
                    with Image.open(staged) as image:
                        image.load()
                    competitor.write_bytes(b"winner")
                    publish(staged, destination)

                getattr(ops, publish.__name__).side_effect = race
                with self.assertRaises(FileExistsError):
                    self.save()
                self.assertEqual(self.target.read_bytes(), b"completed")
                self.assertEqual(competitor.read_bytes(), b"winner")
                self.assertCountEqual(self.target.parent.iterdir(), [self.target, competitor])
                competitor.unlink()

    def test_link_publication_and_format_selection(self):
        with patch.object(automatic_output, "os", wraps=os) as ops:
            ops.name = "posix"
            ops.path = os.path
            for source, requested, fmt in (
                ("page.bmp", "same_as_source", "BMP"),
                ("page.tiff", "same_as_source", "PNG"),
                ("page.png", "jpg", "JPEG"),
                ("page.png", "webp", "WEBP"),
            ):
                with self.subTest(fmt=fmt):
                    self.assertEqual(self.save(source=source, requested=requested), str(self.target))
                    with Image.open(self.target) as saved:
                        saved.load()
                        self.assertEqual(saved.format, fmt)
                    self.assertEqual(list(self.target.parent.iterdir()), [self.target])
                    reference = self.target.with_name("reference")
                    automatic_output.write_image_with_format(
                        str(reference), np.zeros((24, 32, 3), dtype=np.uint8),
                        "jpg" if fmt == "JPEG" else fmt.lower(),
                    )
                    self.assertEqual(self.target.read_bytes(), reference.read_bytes())
                    reference.unlink()
                    self.target.unlink()

    def test_cleanup_error_preserves_cancellation(self):
        cancelled = OperationCancelledError("cancelled")
        with (
            patch.object(automatic_output, "_encode_image", side_effect=cancelled),
            patch.object(os, "unlink", side_effect=PermissionError("locked")),
            self.assertRaises(OperationCancelledError) as caught,
        ):
            self.save()
        self.assertIs(caught.exception, cancelled)
        self.assertIn("locked", str(cancelled.__notes__))
        self.assertFalse(self.target.exists())

    def test_cleanup_error_after_link_does_not_fail_completed_save(self):
        with patch.object(automatic_output, "os", wraps=os) as ops:
            ops.name = "posix"
            ops.path = os.path
            ops.unlink.side_effect = PermissionError("locked")
            with self.assertLogs(automatic_output.__name__, level="WARNING"):
                self.assertEqual(self.save(), str(self.target))
        with Image.open(self.target) as saved:
            saved.load()


class AutomaticOutputTests(unittest.TestCase):
    def test_series_folder_name_strips_trailing_version_suffix(self) -> None:
        self.assertEqual(sanitize_series_folder_name("My Series c12 v03"), "My Series")
        self.assertEqual(sanitize_series_folder_name("Title[v2] c001"), "Title[v2]")

    def test_series_output_dir_uses_result_prefix(self) -> None:
        output_dir = build_series_output_dir("/tmp/project", "example_source_chapter")

        self.assertEqual(
            os.path.basename(output_dir),
            "result_example_source_chapter",
        )

    def test_series_output_dir_preserves_chapter_suffix(self) -> None:
        output_dir = build_series_output_dir("/tmp/project", "source chapter v01 c14")

        self.assertEqual(
            os.path.basename(output_dir),
            "result_source chapter v01 c14",
        )

    def test_series_folder_name_resolves_source_for_temp_page(self) -> None:
        folder_name = resolve_series_folder_name(
            "/mnt/c/ExampleWorkspace/project/tmpabc/001.png",
            source_records={
                r"C:\ExampleWorkspace\project\tmpabc\001.png": {
                    "kind": "archive",
                    "source_path": r"C:\ExampleWorkspace\project\example_source_chapter.pdf",
                }
            },
        )

        self.assertEqual(folder_name, "example_source_chapter")

    def test_series_folder_name_preserves_source_chapter_suffix(self) -> None:
        folder_name = resolve_series_folder_name(
            "/mnt/c/ExampleWorkspace/project/tmpabc/001.png",
            source_records={
                r"C:\ExampleWorkspace\project\tmpabc\001.png": {
                    "kind": "archive",
                    "source_path": r"C:\ExampleWorkspace\project\source chapter v01 c14.cbz",
                }
            },
        )

        self.assertEqual(folder_name, "source chapter v01 c14")

    def test_resolved_settings_apply_project_override(self) -> None:
        settings = resolve_automatic_output_settings(
            default_global_output_settings(),
            {
                "output_use_global": False,
                "output_target": OUTPUT_TARGET_ARCHIVE,
                "output_archive_format": OUTPUT_ARCHIVE_FORMAT_ZIP,
                "output_archive_image_format": OUTPUT_IMAGE_FORMAT_WEBP,
                "output_archive_compression_level": 9,
            },
        )
        self.assertEqual(settings["resolved_automatic_output_target"], OUTPUT_TARGET_ARCHIVE)
        self.assertEqual(settings["resolved_automatic_output_archive_format"], OUTPUT_ARCHIVE_FORMAT_ZIP)
        self.assertEqual(
            settings["resolved_automatic_output_archive_image_format"],
            OUTPUT_IMAGE_FORMAT_WEBP,
        )
        self.assertEqual(settings["resolved_automatic_output_archive_compression_level"], 9)

    def test_build_output_file_name_falls_back_to_png_for_unknown_same_as_source(self) -> None:
        file_name = build_output_file_name(
            "page001",
            "translated",
            "/tmp/page001.tiff",
            {"resolved_automatic_output_image_format": OUTPUT_IMAGE_FORMAT_SAME},
        )
        self.assertEqual(file_name, "page001_translated.png")

    def test_build_output_file_name_keeps_same_as_source_bmp(self) -> None:
        file_name = build_output_file_name(
            "page001",
            "translated",
            "/tmp/page001.bmp",
            {"resolved_automatic_output_image_format": OUTPUT_IMAGE_FORMAT_SAME},
        )
        self.assertEqual(file_name, "page001_translated.bmp")

    def test_write_output_image_creates_requested_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "result.jpg")
            image = np.zeros((20, 10, 3), dtype=np.uint8)
            write_output_image(
                output_path,
                image,
                source_path="/tmp/source.png",
                resolved_settings={
                    "resolved_automatic_output_image_format": OUTPUT_IMAGE_FORMAT_JPG,
                },
            )
            self.assertTrue(os.path.isfile(output_path))

    def test_reserve_unique_dir_uses_suffix_when_directory_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = os.path.join(temp_dir, "result_source chapter v01 c14")
            os.makedirs(output_dir)

            reserved = reserve_unique_dir(output_dir)

            self.assertEqual(os.path.basename(reserved), "result_source chapter v01 c14_001")
            self.assertTrue(os.path.isdir(reserved))

    def test_write_output_image_never_overwrites_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "001_translated.png")
            with open(output_path, "wb") as handle:
                handle.write(b"keep-me")
            image = np.zeros((20, 10, 3), dtype=np.uint8)

            actual_path = write_output_image(
                output_path,
                image,
                source_path="/tmp/source.png",
                resolved_settings={
                    "resolved_automatic_output_image_format": OUTPUT_IMAGE_FORMAT_PNG,
                },
            )

            self.assertEqual(os.path.basename(actual_path), "001_translated_001.png")
            with open(output_path, "rb") as handle:
                self.assertEqual(handle.read(), b"keep-me")
            self.assertTrue(os.path.isfile(actual_path))

    def test_reserve_unique_path_preserves_extension(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "chapter_translated.cbz")
            with open(output_path, "wb") as handle:
                handle.write(b"old")

            reserved = reserve_unique_path(output_path)

            self.assertEqual(os.path.basename(reserved), "chapter_translated_001.cbz")

    def test_make_archive_refuses_to_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_dir = os.path.join(temp_dir, "pages")
            os.makedirs(source_dir)
            image = np.zeros((20, 10, 3), dtype=np.uint8)
            write_archive_image(
                os.path.join(source_dir, "001.png"),
                image,
                resolved_settings={
                    "resolved_automatic_output_archive_image_format": OUTPUT_IMAGE_FORMAT_PNG,
                },
            )
            archive_path = os.path.join(temp_dir, "chapter_translated.cbz")
            with open(archive_path, "wb") as handle:
                handle.write(b"old")

            with self.assertRaises(FileExistsError):
                make_archive(source_dir, output_path=archive_path)

            reserved = reserve_unique_path(archive_path)
            make_archive(source_dir, output_path=reserved)
            self.assertTrue(os.path.isfile(reserved))

    def test_write_archive_image_creates_requested_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "result.webp")
            image = np.zeros((20, 10, 3), dtype=np.uint8)
            write_archive_image(
                output_path,
                image,
                resolved_settings={
                    "resolved_automatic_output_archive_image_format": OUTPUT_IMAGE_FORMAT_WEBP,
                },
            )
            self.assertTrue(os.path.isfile(output_path))

    def test_archive_estimates_cover_all_formats(self) -> None:
        estimates = estimate_archive_options_for_pages(
            [
                {
                    "source_path": "/tmp/page1.png",
                    "byte_size": 1_000_000,
                    "megapixels": 2.5,
                }
            ],
            6,
        )
        self.assertEqual(set(estimates.keys()), {OUTPUT_IMAGE_FORMAT_PNG, OUTPUT_IMAGE_FORMAT_JPG, OUTPUT_IMAGE_FORMAT_WEBP})
        self.assertTrue(format_estimate_ratio_text(estimates[OUTPUT_IMAGE_FORMAT_PNG]).endswith("%"))
        self.assertTrue(format_estimate_seconds_text(estimates[OUTPUT_IMAGE_FORMAT_JPG]["seconds"]))
        self.assertTrue(any(unit in format_estimate_size_text(estimates[OUTPUT_IMAGE_FORMAT_WEBP]["output_bytes"]) for unit in ("B", "KB", "MB", "GB")))

    def test_archive_file_names_match_selected_formats(self) -> None:
        self.assertEqual(
            build_archive_page_file_name(0, 27, "Page 01", OUTPUT_IMAGE_FORMAT_PNG),
            "001_Page 01.png",
        )
        self.assertEqual(
            build_archive_file_name("Series c01 v02", OUTPUT_ARCHIVE_FORMAT_CBZ),
            "Series_translated.cbz",
        )

    def test_translated_archive_file_name_preserves_source_version_suffix_and_format(self) -> None:
        self.assertEqual(
            build_translated_archive_file_name(
                "example source chapter v01 c01 (E)",
                OUTPUT_ARCHIVE_FORMAT_ZIP,
            ),
            "example source chapter v01 c01 (E)_translated.zip",
        )
        self.assertEqual(
            build_translated_archive_file_name(
                "example source chapter v01 c01 (E)",
                OUTPUT_ARCHIVE_FORMAT_CBZ,
            ),
            "example source chapter v01 c01 (E)_translated.cbz",
        )

    def test_forced_archive_output_path_uses_archive_parent_for_single_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            page_a = os.path.join(temp_dir, "extract", "001.png")
            page_b = os.path.join(temp_dir, "extract", "002.png")
            archive_path = os.path.join(temp_dir, "chapter v01 c01 (E).cbz")
            output_path, output_root = resolve_forced_archive_output_path(
                [page_a, page_b],
                fallback_dir=os.path.join(temp_dir, "fallback"),
                fallback_bundle_name="fallback",
                archive_format=OUTPUT_ARCHIVE_FORMAT_CBZ,
                source_records={
                    page_a: {"kind": "archive", "source_path": archive_path},
                    page_b: {"kind": "archive", "source_path": archive_path},
                },
            )
            self.assertEqual(output_root, temp_dir)
            self.assertEqual(
                output_path,
                os.path.join(temp_dir, "chapter v01 c01 (E)_translated.cbz"),
            )

    def test_forced_archive_output_path_uses_single_loose_image_parent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            page = os.path.join(temp_dir, "page 001.png")
            output_path, output_root = resolve_forced_archive_output_path(
                [page],
                fallback_dir=os.path.join(temp_dir, "fallback"),
                fallback_bundle_name="fallback",
                archive_format=OUTPUT_ARCHIVE_FORMAT_ZIP,
            )
            self.assertEqual(output_root, temp_dir)
            self.assertEqual(output_path, os.path.join(temp_dir, "page 001_translated.zip"))

    def test_forced_archive_output_path_falls_back_for_mixed_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path, output_root = resolve_forced_archive_output_path(
                [os.path.join(temp_dir, "a.png"), os.path.join(temp_dir, "b.png")],
                fallback_dir=os.path.join(temp_dir, "result_demo"),
                fallback_bundle_name="demo",
                archive_format=OUTPUT_ARCHIVE_FORMAT_CBZ,
            )
            self.assertEqual(output_root, os.path.join(temp_dir, "result_demo"))
            self.assertEqual(output_path, os.path.join(temp_dir, "result_demo", "demo_translated.cbz"))


if __name__ == "__main__":
    unittest.main()
