from __future__ import annotations

import errno
import hashlib
import os
import re
import shutil
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import img2pdf
import imkit as imk
import numpy as np
import pikepdf
from PIL import Image, ImageCms, features

from modules.utils import pdf_pages as pdf_pages_module
from modules.utils.file_handler import (
    FileHandler,
    ensure_prepared_path_materialized,
    get_prepared_path_source,
)
from modules.utils.exceptions import OperationCancelledError
from modules.ocr.base import OCREngine
from modules.utils.archives import list_archive_image_entries
from app.controllers.open_workspace import OpenWorkspaceCoordinator
from modules.utils.pdf_pages import (
    PDF_RENDER_LONG_SIDE_LIMIT,
    PDF_RENDER_PIXEL_LIMIT,
    _PDF_CACHE,
    _page_objects,
    _requested_dpi,
    PdfImportError,
    PdfPagePlan,
    _render_dimensions,
    close_pdf_cache,
    materialize_page,
    materialize_transaction,
    scan_pdf,
    validate_materialized_page,
)


def _prepend_content(pdf: pikepdf.Pdf, prefix: bytes, suffix: bytes) -> None:
    page = pdf.pages[0]
    page.obj["/Contents"] = pikepdf.Array(
        [pdf.make_stream(prefix), page.obj["/Contents"], pdf.make_stream(suffix)]
    )


def _append_duplicate_image(pdf: pikepdf.Pdf) -> None:
    page = pdf.pages[0]
    page.obj["/Contents"] = pikepdf.Array(
        [page.obj["/Contents"], page.obj["/Contents"]]
    )


def _jpeg_sampling_factors(path: str) -> list[int]:
    data = Path(path).read_bytes()
    offset = 2
    while offset < len(data):
        if data[offset] != 0xFF:
            offset += 1
            continue
        while data[offset] == 0xFF:
            offset += 1
        marker = data[offset]
        offset += 1
        if marker in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
            components = data[offset + 7]
            return [
                data[offset + 9 + 3 * index]
                for index in range(components)
            ]
        if marker in {0xD8, 0xD9} or 0xD0 <= marker <= 0xD7:
            continue
        offset += int.from_bytes(data[offset : offset + 2], "big")
    return []


class PdfPagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="ct_pdf_test_")

    def tearDown(self) -> None:
        close_pdf_cache()
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _path(self, name: str) -> str:
        return os.path.join(self.temp_dir, name)

    def _image_pdf(
        self,
        *,
        image_format: str = "JPEG",
        count: int = 1,
        mode: str = "RGB",
    ) -> tuple[str, list[str]]:
        image_paths: list[str] = []
        suffix = {
            "JPEG": ".jpg",
            "PNG": ".png",
            "JPEG2000": ".jp2",
            "TIFF": ".tiff",
        }[image_format]
        for index in range(count):
            image_path = self._path(f"source_{index}{suffix}")
            color = (20 + index, 40 + index, 60 + index) if mode == "RGB" else 80 + index
            image = Image.new(mode, (120, 80), color)
            save_args = {"quality": 92} if image_format == "JPEG" else {}
            if image_format == "TIFF":
                save_args["compression"] = "tiff_adobe_deflate"
            image.save(image_path, image_format, **save_args)
            image_paths.append(image_path)
        pdf_path = self._path("source.pdf")
        Path(pdf_path).write_bytes(img2pdf.convert(image_paths))
        return pdf_path, image_paths

    def _rewrite_pdf(self, source: str, destination: str, mutator) -> str:
        with pikepdf.open(source) as pdf:
            mutator(pdf)
            pdf.save(destination)
        return destination

    def _expand_page_without_resampling(self, source: str, destination: str) -> str:
        def expand(pdf) -> None:
            page = pdf.pages[0]
            contents = bytes(page.obj["/Contents"].read_bytes())
            match = re.search(
                rb"(?m)^([-0-9.]+) 0 0 ([-0-9.]+) [-0-9.]+ [-0-9.]+ cm$",
                contents,
            )
            self.assertIsNotNone(match)
            width = 3000.0
            height = width * float(match.group(2)) / float(match.group(1))
            contents = contents[: match.start()] + (
                f"{width:.4f} 0 0 {height:.4f} 0 0 cm".encode()
            ) + contents[match.end() :]
            page.obj["/Contents"] = pdf.make_stream(contents)
            page.obj["/MediaBox"] = pikepdf.Array([0, 0, width, height])

        return self._rewrite_pdf(source, destination, expand)

    def _assert_working_image_contract(self, path: str) -> None:
        image = imk.read_image(path)
        self.assertIsInstance(image, np.ndarray)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.ndim, 3)
        self.assertEqual(image.shape[2], 3)

        class RecordingOcr(OCREngine):
            def initialize(self, **kwargs) -> None:
                pass

            def process_image(self, img, blk_list):
                self.received = img
                return blk_list

        adapter = RecordingOcr()
        adapter.process_image(image, [])
        self.assertEqual(adapter.received.shape, image.shape)
        self.assertEqual(adapter.received.dtype, np.uint8)

    def test_jpeg_native_copy_preserves_encoded_and_rgb_hashes(self) -> None:
        pdf_path, images = self._image_pdf(image_format="JPEG")
        _identity, plans = scan_pdf(pdf_path)

        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].strategy, "native")
        self.assertEqual(plans[0].extension, ".jpg")

        output = self._path("page.jpg")
        materialize_page(pdf_path, plans[0], output)
        self.assertEqual(Path(output).read_bytes(), Path(images[0]).read_bytes())
        self.assertTrue(validate_materialized_page(plans[0], output))
        self._assert_working_image_contract(output)

    def test_native_oracle_failure_forces_render_without_lossless_downgrade(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")

        with mock.patch(
            "modules.utils.pdf_pages._native_candidate", return_value=None
        ), mock.patch(
            "modules.utils.pdf_pages._lossless_candidate",
            side_effect=AssertionError("native formats must not downgrade to lossless"),
        ):
            plan = scan_pdf(pdf_path)[1][0]

        self.assertEqual(plan.strategy, "render")

    def test_jpeg2000_native_copy_preserves_boxed_codestream(self) -> None:
        if not features.check("jpg_2000"):
            self.skipTest("Pillow JPEG2000 support is unavailable")
        pdf_path, images = self._image_pdf(image_format="JPEG2000")
        _identity, plans = scan_pdf(pdf_path)

        self.assertEqual(plans[0].strategy, "native")
        self.assertEqual(plans[0].extension, ".jp2")
        output = self._path("page.jp2")
        materialize_page(pdf_path, plans[0], output)
        self.assertEqual(Path(output).read_bytes(), Path(images[0]).read_bytes())
        self._assert_working_image_contract(output)

    def test_jpeg2000_without_pdf_colorspace_can_still_be_native(self) -> None:
        if not features.check("jpg_2000"):
            self.skipTest("Pillow JPEG2000 support is unavailable")
        source, _images = self._image_pdf(image_format="JPEG2000")
        altered = self._path("jp2_without_colorspace.pdf")

        def remove_colorspace(pdf) -> None:
            stream = next(iter(pdf.pages[0].images.values()))
            del stream["/ColorSpace"]

        self._rewrite_pdf(source, altered, remove_colorspace)
        _identity, plans = scan_pdf(altered)
        self.assertEqual(plans[0].strategy, "native")
        self.assertEqual(plans[0].extension, ".jp2")

    def test_raw_j2k_native_copy_preserves_codestream(self) -> None:
        if not features.check("jpg_2000"):
            self.skipTest("Pillow JPEG2000 support is unavailable")
        image_path = self._path("source.j2k")
        Image.new("RGB", (120, 80), (20, 40, 60)).save(
            image_path, "JPEG2000", no_jp2=True
        )
        pdf_path = self._path("raw_j2k.pdf")
        Path(pdf_path).write_bytes(img2pdf.convert(image_path))

        _identity, plans = scan_pdf(pdf_path)
        self.assertEqual(plans[0].strategy, "native")
        self.assertEqual(plans[0].extension, ".j2k")
        output = self._path("page.j2k")
        materialize_page(pdf_path, plans[0], output)
        self.assertEqual(Path(output).read_bytes(), Path(image_path).read_bytes())
        self._assert_working_image_contract(output)

    def test_native_bytes_survive_virtual_render_cap(self) -> None:
        if not features.check("jpg_2000"):
            self.skipTest("Pillow JPEG2000 support is unavailable")
        requested, _render_size, _applied_dpi, capped = pdf_pages_module._render_dimensions(
            (3000.0, 2000.0), 1.0, 600.0
        )
        self.assertTrue(capped)
        self.assertGreater(requested[0] * requested[1], PDF_RENDER_PIXEL_LIMIT)
        for image_format, extension in (("JPEG", ".jpg"), ("JPEG2000", ".jp2"), ("raw_j2k", ".j2k")):
            with self.subTest(image_format=image_format):
                if image_format == "raw_j2k":
                    image_path = self._path("wide_source.j2k")
                    Image.new("RGB", (120, 80), (20, 40, 60)).save(
                        image_path, "JPEG2000", no_jp2=True
                    )
                    source = self._path("wide_source.pdf")
                    Path(source).write_bytes(img2pdf.convert(image_path))
                    images = [image_path]
                else:
                    source, images = self._image_pdf(image_format=image_format)
                capped = self._expand_page_without_resampling(
                    source, self._path(f"capped_{image_format}.pdf")
                )

                with mock.patch(
                    "modules.utils.pdf_pages._render_dimensions",
                    wraps=pdf_pages_module._render_dimensions,
                ) as render_dimensions:
                    plan = scan_pdf(capped)[1][0]
                self.assertEqual(plan.strategy, "native")
                self.assertEqual(plan.extension, extension)
                self.assertEqual((plan.width, plan.height), (120, 80))
                self.assertEqual(plan.requested_size, (120, 80))
                self.assertEqual(plan.render_size, (120, 80))
                self.assertFalse(plan.cap_applied)
                self.assertIsNone(plan.warning_payload())
                restored = type(plan).from_dict(plan.to_dict())
                self.assertEqual(restored, plan)
                self.assertIsNone(restored.warning_payload())
                render_dimensions.assert_not_called()

                output = self._path(f"capped{extension}")
                materialize_page(capped, plan, output)
                self.assertEqual(Path(output).read_bytes(), Path(images[0]).read_bytes())
                self.assertEqual(plan.encoded_sha256, pdf_pages_module._sha256_bytes(Path(images[0]).read_bytes()))

        source, _images = self._image_pdf(image_format="PNG")
        capped_flate = self._expand_page_without_resampling(
            source, self._path("capped_flate.pdf")
        )
        plan = scan_pdf(capped_flate)[1][0]
        self.assertEqual(plan.strategy, "render")
        self.assertTrue(plan.cap_applied)
        self.assertIsNotNone(plan.warning_payload())

    def test_rgb_pixel_sha_skips_same_mode_conversion(self) -> None:
        image = Image.new("RGB", (2, 2), (1, 2, 3))
        expected = hashlib.sha256(image.tobytes()).hexdigest()

        with mock.patch.object(
            Image.Image,
            "convert",
            side_effect=AssertionError("RGB hashing must reuse the source buffer"),
        ):
            self.assertEqual(pdf_pages_module._pixel_sha(image), expected)

    def test_native_candidate_checks_declared_size_before_read_or_bitmap(self) -> None:
        self.assertTrue(pdf_pages_module._source_dimensions_are_safe((10_000, 10_000)))
        self.assertFalse(pdf_pages_module._source_dimensions_are_safe((10_001, 10_000)))
        stream = SimpleNamespace(
            get=lambda key, default=None: {
                "/Filter": pikepdf.Name("/DCTDecode"),
                "/DecodeParms": None,
                "/Width": 25_001,
                "/Height": 1,
            }.get(key, default),
            read_raw_bytes=mock.Mock(side_effect=AssertionError("must not read")),
        )
        pdfium_image = SimpleNamespace(
            get_px_size=lambda: (25_001, 1),
            get_bitmap=mock.Mock(side_effect=AssertionError("must not allocate")),
        )

        self.assertIsNone(
            pdf_pages_module._native_candidate(
                stream, pdfium_image, object(), object(), object()
            )
        )
        stream.read_raw_bytes.assert_not_called()
        pdfium_image.get_bitmap.assert_not_called()

    def test_native_candidate_checks_declared_encoded_bytes_before_read(self) -> None:
        stream = SimpleNamespace(
            get=lambda key, default=None: {
                "/Filter": pikepdf.Name("/DCTDecode"),
                "/DecodeParms": None,
                "/Width": 120,
                "/Height": 80,
                "/Length": pdf_pages_module.PDF_DECODE_BUFFER_LIMIT + 1,
            }.get(key, default),
            read_raw_bytes=mock.Mock(side_effect=AssertionError("must not read")),
        )
        pdfium_image = SimpleNamespace(
            get_px_size=lambda: (120, 80),
            get_bitmap=mock.Mock(side_effect=AssertionError("must not allocate")),
        )

        self.assertIsNone(
            pdf_pages_module._native_candidate(
                stream, pdfium_image, object(), object(), object()
            )
        )
        stream.read_raw_bytes.assert_not_called()
        pdfium_image.get_bitmap.assert_not_called()

    def test_native_candidate_checks_header_size_before_load_or_bitmap(self) -> None:
        raw = self._path("header_source.jpg")
        Image.new("RGB", (120, 80), (20, 40, 60)).save(raw, "JPEG")
        data = Path(raw).read_bytes()
        stream = SimpleNamespace(
            get=lambda key, default=None: {
                "/Filter": pikepdf.Name("/DCTDecode"),
                "/DecodeParms": None,
                "/Width": 119,
                "/Height": 80,
                "/Length": len(data),
                "/ColorSpace": pikepdf.Name("/DeviceRGB"),
                "/BitsPerComponent": 8,
            }.get(key, default),
            read_raw_bytes=lambda: data,
        )
        image = SimpleNamespace(
            size=(120, 80),
            mode="RGB",
            load=mock.Mock(),
            close=mock.Mock(),
        )
        pdfium_image = SimpleNamespace(
            get_px_size=lambda: (119, 80),
            get_bitmap=mock.Mock(side_effect=AssertionError("must not allocate")),
        )

        with mock.patch("modules.utils.pdf_pages.Image.open", return_value=image):
            self.assertIsNone(
                pdf_pages_module._native_candidate(
                    stream, pdfium_image, object(), object(), object()
                )
            )
        image.load.assert_not_called()
        image.close.assert_called_once()
        pdfium_image.get_bitmap.assert_not_called()

    def test_native_comparison_buffer_limit_precedes_load(self) -> None:
        raw = b"\xff\xd8\xff"
        stream = SimpleNamespace(
            get=lambda key, default=None: {
                "/Filter": pikepdf.Name("/DCTDecode"),
                "/DecodeParms": None,
                "/Width": 5_600,
                "/Height": 5_600,
                "/Length": len(raw),
                "/ColorSpace": pikepdf.Name("/DeviceCMYK"),
                "/BitsPerComponent": 8,
            }.get(key, default),
            read_raw_bytes=lambda: raw,
        )
        image = SimpleNamespace(
            size=(5_600, 5_600),
            mode="CMYK",
            load=mock.Mock(),
            close=mock.Mock(),
        )
        pdfium_image = SimpleNamespace(
            get_px_size=lambda: (5_600, 5_600),
            get_bitmap=mock.Mock(side_effect=AssertionError("must not allocate")),
        )

        with mock.patch("modules.utils.pdf_pages.Image.open", return_value=image):
            self.assertIsNone(
                pdf_pages_module._native_candidate(
                    stream, pdfium_image, object(), object(), object()
                )
            )
        image.load.assert_not_called()
        image.close.assert_called_once()
        pdfium_image.get_bitmap.assert_not_called()

    def test_direct_geometry_checks_aspect_ratio_cross_product(self) -> None:
        page_object = SimpleNamespace(get=lambda _key: None)
        pike_pdf = SimpleNamespace(Root=SimpleNamespace(get=lambda _key: None))
        matrix = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        image = SimpleNamespace(
            get_bounds=lambda: (0.0, 0.0, 120.0, 80.0),
            get_matrix=lambda: SimpleNamespace(get=lambda: tuple(matrix)),
        )
        page = SimpleNamespace(obj=page_object)

        def geometry_is_safe(height: float) -> bool:
            box = (0.0, 0.0, 120.0, height)
            image.get_bounds = lambda: box
            return pdf_pages_module._direct_geometry_is_safe(
                pike_pdf, page, image, box, box, box, (120, 80), 1.0, 0
            )

        self.assertTrue(geometry_is_safe(80.00004))
        self.assertFalse(geometry_is_safe(80.0002))
        matrix[:] = [1e-5, 5e-12, 0.0, 1e-5, 0.0, 0.0]
        self.assertTrue(geometry_is_safe(80.0))
        matrix[1] = 1e-8
        self.assertFalse(geometry_is_safe(80.0))

    def test_icc_native_copy_requires_page_rgb_match(self) -> None:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        source, _images = self._image_pdf(image_format="JPEG")

        def add_icc(pdf) -> None:
            stream = next(iter(pdf.pages[0].images.values()))
            icc = pdf.make_stream(profile)
            icc["/N"] = 3
            icc["/Alternate"] = pikepdf.Name("/DeviceRGB")
            stream["/ColorSpace"] = pikepdf.Array(
                [pikepdf.Name("/ICCBased"), icc]
            )

        icc_path = self._rewrite_pdf(source, self._path("icc_equal.pdf"), add_icc)
        _identity, plans = scan_pdf(icc_path)
        self.assertEqual(plans[0].strategy, "native")
        self.assertEqual(plans[0].extension, ".jpg")

        close_pdf_cache(icc_path)
        with mock.patch(
            "modules.utils.pdf_pages._pdfium_page_rgb",
            return_value=Image.new("RGB", (120, 80), (0, 0, 0)),
        ) as page_rgb:
            _identity, plans = scan_pdf(icc_path)
        self.assertEqual(plans[0].strategy, "render")
        page_rgb.assert_called_once()

    def test_default_colorspace_and_output_intent_require_page_rgb_match(self) -> None:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        source, _images = self._image_pdf(image_format="JPEG")

        def add_default_rgb(pdf) -> None:
            icc = pdf.make_stream(profile)
            icc["/N"] = 3
            icc["/Alternate"] = pikepdf.Name("/DeviceRGB")
            pdf.pages[0].obj["/Resources"]["/ColorSpace"] = pikepdf.Dictionary(
                DefaultRGB=pikepdf.Array([pikepdf.Name("/ICCBased"), icc])
            )

        def add_output_intent(pdf) -> None:
            icc = pdf.make_stream(profile)
            icc["/N"] = 3
            pdf.Root["/OutputIntents"] = pikepdf.Array(
                [
                    pikepdf.Dictionary(
                        Type=pikepdf.Name("/OutputIntent"),
                        S=pikepdf.Name("/GTS_PDFA1"),
                        OutputConditionIdentifier=pikepdf.String("sRGB"),
                        DestOutputProfile=icc,
                    )
                ]
            )

        for name, mutator in (
            ("default_rgb", add_default_rgb),
            ("output_intent", add_output_intent),
        ):
            with self.subTest(name=name):
                path = self._rewrite_pdf(source, self._path(f"{name}.pdf"), mutator)
                with mock.patch(
                    "modules.utils.pdf_pages._pdfium_page_rgb",
                    return_value=Image.new("RGB", (120, 80), (0, 0, 0)),
                ) as page_rgb:
                    _identity, plans = scan_pdf(path)
                self.assertEqual(plans[0].strategy, "render")
                page_rgb.assert_called_once()
                close_pdf_cache(path)

    def test_flate_rgb_is_lossless_png(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        _identity, plans = scan_pdf(pdf_path)

        self.assertEqual(plans[0].strategy, "lossless")
        self.assertEqual(plans[0].extension, ".png")
        output = self._path("page.png")
        materialize_page(pdf_path, plans[0], output)
        with Image.open(output) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (120, 80))
        self.assertTrue(validate_materialized_page(plans[0], output))
        self._assert_working_image_contract(output)

    def test_flate_rgb_can_be_imported_as_jpeg_without_changing_native_pages(self) -> None:
        flate_pdf, _images = self._image_pdf(image_format="PNG")
        flate_copy = self._path("flate.pdf")
        os.replace(flate_pdf, flate_copy)
        flate_pdf = flate_copy
        source_identity, png_plans = scan_pdf(flate_pdf, "png")
        with mock.patch(
            "modules.utils.pdf_pages._jpeg_bytes",
            wraps=pdf_pages_module._jpeg_bytes,
        ) as jpeg_encoder:
            _jpeg_identity, jpeg_plans = scan_pdf(flate_pdf, "jpeg")
            self.assertEqual(jpeg_encoder.call_count, 0)

        self.assertEqual(jpeg_plans[0].strategy, "lossless")
        self.assertEqual(jpeg_plans[0].extension, ".jpg")
        self.assertEqual(jpeg_plans[0].import_format, "jpeg")
        self.assertIsNone(jpeg_plans[0].encoded_sha256)
        self.assertIsNone(jpeg_plans[0].encoded_size)
        self.assertEqual(jpeg_plans[0].source_identity, source_identity)
        self.assertEqual(png_plans[0].schema_version, jpeg_plans[0].schema_version)
        jpeg_output = self._path("converted.jpg")
        with mock.patch(
            "modules.utils.pdf_pages._jpeg_bytes",
            wraps=pdf_pages_module._jpeg_bytes,
        ) as jpeg_encoder:
            receipt = materialize_page(flate_pdf, jpeg_plans[0], jpeg_output)
            self.assertEqual(jpeg_encoder.call_count, 1)
        self.assertIsNotNone(receipt)
        with Image.open(jpeg_output) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.mode, "RGB")
            self.assertTrue(all(value == 1 for table in image.quantization.values() for value in table))
        self.assertEqual(_jpeg_sampling_factors(jpeg_output), [0x11, 0x11, 0x11])
        self.assertTrue(validate_materialized_page(jpeg_plans[0], jpeg_output, receipt))
        forged_output = self._path("forged.jpg")
        Image.new("RGB", (120, 80), (220, 20, 20)).save(
            forged_output,
            "JPEG",
            quality=100,
            subsampling=0,
        )
        self.assertFalse(validate_materialized_page(jpeg_plans[0], forged_output, receipt))

        native_pdf, native_images = self._image_pdf(image_format="JPEG")
        _identity, native_plans = scan_pdf(native_pdf, "png")
        _identity, native_jpeg_plans = scan_pdf(native_pdf, "jpeg")
        self.assertEqual(native_plans[0].strategy, "native")
        self.assertEqual(native_plans[0].extension, ".jpg")
        self.assertEqual(native_jpeg_plans[0].strategy, "native")
        self.assertEqual(native_jpeg_plans[0].extension, ".jpg")
        native_output = self._path("native.jpg")
        materialize_page(native_pdf, native_plans[0], native_output)
        self.assertEqual(Path(native_output).read_bytes(), Path(native_images[0]).read_bytes())
        native_jpeg_output = self._path("native_requested_jpeg.jpg")
        materialize_page(native_pdf, native_jpeg_plans[0], native_jpeg_output)
        self.assertEqual(
            Path(native_jpeg_output).read_bytes(),
            Path(native_images[0]).read_bytes(),
        )

        close_pdf_cache(flate_pdf)
        after_eviction = self._path("after_eviction.jpg")
        materialize_page(flate_pdf, jpeg_plans[0], after_eviction)
        self.assertTrue(validate_materialized_page(jpeg_plans[0], after_eviction))

    def test_rendered_page_uses_selected_jpeg_format(self) -> None:
        pdf_path = self._path("blank.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page(page_size=(72, 72))
            pdf.save(pdf_path)
        plan = scan_pdf(pdf_path, "jpeg")[1][0]
        self.assertEqual(plan.strategy, "render")
        self.assertEqual(plan.extension, ".jpg")
        output = self._path("blank.jpg")
        materialize_page(pdf_path, plan, output)
        with Image.open(output) as image:
            self.assertEqual(image.format, "JPEG")
            self.assertEqual(image.mode, "RGB")
            self.assertTrue(all(value == 1 for table in image.quantization.values() for value in table))
        self.assertEqual(_jpeg_sampling_factors(output), [0x11, 0x11, 0x11])
        self.assertTrue(validate_materialized_page(plan, output))
        invalid_output = self._path("blank_invalid.jpg")
        Image.new("RGB", plan.render_size, (255, 255, 255)).save(
            invalid_output,
            "JPEG",
            quality=95,
            subsampling=2,
        )
        self.assertFalse(validate_materialized_page(plan, invalid_output))

    def test_flate_cmyk_uses_pdfium_rgb_instead_of_tiff(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="TIFF", mode="CMYK")
        _identity, plans = scan_pdf(pdf_path)

        self.assertEqual(plans[0].strategy, "render")
        self.assertEqual(plans[0].extension, ".png")
        output = self._path("page.png")
        materialize_page(pdf_path, plans[0], output)
        with Image.open(output) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, plans[0].render_size)
        self.assertTrue(validate_materialized_page(plans[0], output))
        self._assert_working_image_contract(output)

    def test_file_handler_preflight_accepts_two_formats_for_one_pdf(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG", count=2)
        handler = FileHandler()
        png_paths = handler.prepare_files([pdf_path], import_format="png")
        jpeg_paths = handler.prepare_files([pdf_path], extend=True, import_format="jpeg")

        self.assertFalse(os.path.exists(png_paths[1]))
        self.assertFalse(os.path.exists(jpeg_paths[1]))
        self.assertEqual(handler.preflight_for_processing(png_paths + jpeg_paths), 4)
        self.assertTrue(handler.pre_materialize(png_paths + jpeg_paths))
        self.assertTrue(os.path.isfile(png_paths[1]))
        self.assertTrue(os.path.isfile(jpeg_paths[1]))
        self.assertTrue(png_paths[1].endswith(".png"))
        self.assertTrue(jpeg_paths[1].endswith(".jpg"))
        jpeg_source = get_prepared_path_source(jpeg_paths[1])
        self.assertIsNotNone(jpeg_source["entry"].get("materialized_receipt"))

    def test_mixed_format_transaction_hashes_source_once(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        png_plan = scan_pdf(pdf_path, "png")[1][0]
        jpeg_plan = scan_pdf(pdf_path, "jpeg")[1][0]

        with mock.patch(
            "modules.utils.pdf_pages._source_identity",
            wraps=pdf_pages_module._source_identity,
        ) as identity:
            materialize_transaction(
                pdf_path,
                [
                    (png_plan, self._path("mixed_transaction.png")),
                    (jpeg_plan, self._path("mixed_transaction.jpg")),
                ],
            )

        self.assertEqual(identity.call_count, 1)

    def test_staged_validation_decodes_once_with_bounded_reads(self) -> None:
        native_pdf, _images = self._image_pdf(image_format="JPEG", count=2)
        native_plans = scan_pdf(native_pdf)[1]
        real_standalone_image = pdf_pages_module._standalone_image
        with mock.patch(
            "modules.utils.pdf_pages._standalone_image",
            wraps=real_standalone_image,
        ) as standalone_image:
            materialize_transaction(
                native_pdf,
                [
                    (native_plans[0], self._path("native_0.jpg")),
                    (native_plans[1], self._path("native_1.jpg")),
                ],
            )
        self.assertEqual(standalone_image.call_count, 4)

        flate_pdf, _images = self._image_pdf(image_format="PNG")
        plans = {
            import_format: scan_pdf(flate_pdf, import_format)[1][0]
            for import_format in ("png", "jpeg")
        }
        real_image_open = Image.open
        real_open = open
        staged_decodes: dict[str, int] = {}
        read_sizes: list[int] = []

        class BoundedReadFile:
            def __init__(self, handle) -> None:
                self.handle = handle

            def __getattr__(self, name):
                return getattr(self.handle, name)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return self.handle.__exit__(*args)

            def read(self, size=-1):
                if size is None or size < 0:
                    raise AssertionError("staged image reads must stay bounded")
                read_sizes.append(size)
                return self.handle.read(size)

        def count_staged_decode(source, *args, **kwargs):
            source_path = getattr(source, "name", None)
            if source_path and ".pdf_staging_" in os.fsdecode(source_path):
                path = os.path.abspath(os.fsdecode(source_path))
                staged_decodes[path] = staged_decodes.get(path, 0) + 1
            return real_image_open(source, *args, **kwargs)

        def guard_staged_open(path, mode="r", *args, **kwargs):
            handle = real_open(path, mode, *args, **kwargs)
            if ".pdf_staging_" in os.fsdecode(path) and mode == "rb":
                return BoundedReadFile(handle)
            return handle

        with mock.patch("builtins.open", side_effect=guard_staged_open), mock.patch(
            "modules.utils.pdf_pages.Image.open", side_effect=count_staged_decode
        ):
            materialize_transaction(
                flate_pdf,
                [
                    (plans["png"], self._path("flate.png")),
                    (plans["jpeg"], self._path("flate.jpg")),
                ],
            )
        self.assertEqual(sorted(staged_decodes.values()), [1, 1])
        self.assertTrue(read_sizes)
        self.assertTrue(all(size > 0 for size in read_sizes))

        render_pdf = self._path("blank.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page(page_size=(72, 72))
            pdf.save(render_pdf)
        render_plan = scan_pdf(render_pdf)[1][0]
        staged_decodes.clear()
        read_sizes.clear()
        with mock.patch("builtins.open", side_effect=guard_staged_open), mock.patch(
            "modules.utils.pdf_pages.Image.open", side_effect=count_staged_decode
        ):
            materialize_transaction(
                render_pdf,
                [(render_plan, self._path("render.png"))],
            )
        self.assertEqual(sorted(staged_decodes.values()), [1])
        self.assertTrue(read_sizes)
        self.assertTrue(all(size > 0 for size in read_sizes))

    def test_prepared_jpeg_receipt_rejects_valid_but_replaced_image(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        handler = FileHandler()
        self.addCleanup(handler.cleanup)
        prepared = handler.prepare_files([pdf_path], import_format="jpeg")
        original = Path(prepared[0]).read_bytes()
        source = get_prepared_path_source(prepared[0])
        entry = source["entry"]
        self.assertIsNotNone(entry.get("materialized_receipt"))

        Image.new("RGB", (120, 80), (220, 20, 20)).save(
            prepared[0],
            "JPEG",
            quality=100,
            subsampling=0,
        )
        self.assertTrue(ensure_prepared_path_materialized(prepared[0]))
        self.assertEqual(Path(prepared[0]).read_bytes(), original)

    def test_two_lazy_callers_serialize_jpeg_publish_and_receipt(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG", count=2)
        handler = FileHandler()
        self.addCleanup(handler.cleanup)
        prepared = handler.prepare_files([pdf_path], import_format="jpeg")
        page_path = prepared[1]
        entry = get_prepared_path_source(page_path)["entry"]
        published = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        second_saw_unreceipted_file = threading.Event()
        second_deleted_file = threading.Event()
        call_lock = threading.Lock()
        page_materializations = 0
        real_materialize_page = pdf_pages_module.materialize_page
        real_isfile = os.path.isfile
        real_remove = os.remove

        def pause_after_publish(*args, **kwargs):
            nonlocal page_materializations
            receipt = real_materialize_page(*args, **kwargs)
            with call_lock:
                page_materializations += 1
                first_call = page_materializations == 1
            if first_call:
                published.set()
                self.assertTrue(release_first.wait(timeout=5))
            return receipt

        def observe_isfile(path):
            exists = real_isfile(path)
            if (
                threading.current_thread().name.endswith("_1")
                and os.path.abspath(os.fspath(path)) == os.path.abspath(page_path)
                and exists
                and entry.get("materialized_receipt") is None
            ):
                second_saw_unreceipted_file.set()
            return exists

        def observe_remove(path, *args, **kwargs):
            if (
                threading.current_thread().name.endswith("_1")
                and os.path.abspath(os.fspath(path)) == os.path.abspath(page_path)
            ):
                second_deleted_file.set()
            return real_remove(path, *args, **kwargs)

        with mock.patch(
            "modules.utils.archives.materialize_page",
            side_effect=pause_after_publish,
        ), mock.patch(
            "modules.utils.pdf_pages._jpeg_bytes",
            wraps=pdf_pages_module._jpeg_bytes,
        ) as jpeg_encoder, mock.patch(
            "modules.utils.file_handler.os.path.isfile",
            side_effect=observe_isfile,
        ), mock.patch(
            "modules.utils.file_handler.os.remove",
            side_effect=observe_remove,
        ):
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="receipt-race") as executor:
                first = executor.submit(ensure_prepared_path_materialized, page_path)
                self.assertTrue(published.wait(timeout=5))
                self.assertIsNone(entry.get("materialized_receipt"))

                def ensure_second() -> bool:
                    second_started.set()
                    return ensure_prepared_path_materialized(page_path)

                second = executor.submit(ensure_second)
                try:
                    self.assertTrue(second_started.wait(timeout=5))
                    self.assertFalse(second_saw_unreceipted_file.wait(timeout=0.5))
                finally:
                    release_first.set()
                self.assertTrue(first.result(timeout=5))
                self.assertTrue(second.result(timeout=5))

        self.assertFalse(second_deleted_file.is_set())
        self.assertEqual(page_materializations, 1)
        self.assertEqual(jpeg_encoder.call_count, 1)
        receipt = entry.get("materialized_receipt")
        self.assertIsNotNone(receipt)
        self.assertTrue(validate_materialized_page(
            PdfPagePlan.from_dict(entry["pdf_plan"]), page_path, receipt
        ))

    def test_transaction_reuses_receipt_and_preserves_replaced_output(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        plan = scan_pdf(pdf_path, "jpeg")[1][0]
        output = self._path("receipt_transaction.jpg")
        receipt = materialize_transaction(pdf_path, [(plan, output)])[
            os.path.abspath(output)
        ]
        original = Path(output).read_bytes()

        repeated = materialize_transaction(pdf_path, [(plan, output, receipt)])
        self.assertEqual(repeated[os.path.abspath(output)], receipt)
        self.assertEqual(Path(output).read_bytes(), original)

        Image.new("RGB", (120, 80), (220, 20, 20)).save(
            output,
            "JPEG",
            quality=100,
            subsampling=0,
        )
        forged = Path(output).read_bytes()
        with self.assertRaises(PdfImportError) as raised:
            materialize_transaction(pdf_path, [(plan, output, receipt)])

        self.assertEqual(raised.exception.detail_code, "output_validation_failed")
        self.assertEqual(Path(output).read_bytes(), forged)

    def test_single_materialization_preserves_destination_if_staging_changes(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        plan = scan_pdf(pdf_path, "jpeg")[1][0]
        output = self._path("single_mutated_stage.jpg")
        receipt = materialize_page(pdf_path, plan, output)
        original = Path(output).read_bytes()
        real_receipt = pdf_pages_module._materialization_receipt
        real_replace = os.replace
        replace_calls = 0

        def receipt_then_mutate(receipt_plan, staged_path, content_seal=None):
            result = real_receipt(receipt_plan, staged_path, content_seal)
            with open(staged_path, "r+b") as staged:
                staged.seek(-1, os.SEEK_END)
                last_byte = staged.read(1)
                staged.seek(-1, os.SEEK_END)
                staged.write(bytes([last_byte[0] ^ 1]))
            return result

        def record_replace(source, destination):
            nonlocal replace_calls
            replace_calls += 1
            return real_replace(source, destination)

        with mock.patch(
            "modules.utils.pdf_pages._materialization_receipt",
            side_effect=receipt_then_mutate,
        ), mock.patch(
            "modules.utils.pdf_pages.os.replace",
            side_effect=record_replace,
        ):
            with self.assertRaises(PdfImportError) as raised:
                materialize_page(pdf_path, plan, output)

        self.assertEqual(raised.exception.detail_code, "output_validation_failed")
        self.assertEqual(replace_calls, 0)
        self.assertEqual(Path(output).read_bytes(), original)
        self.assertTrue(validate_materialized_page(plan, output, receipt))

    def test_transaction_rolls_back_new_outputs_if_staging_changes_after_receipt(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG", count=3)
        plans = scan_pdf(pdf_path, "jpeg")[1]
        existing = self._path("existing_before_stage_change.jpg")
        existing_receipt = materialize_transaction(pdf_path, [(plans[0], existing)])[
            os.path.abspath(existing)
        ]
        existing_bytes = Path(existing).read_bytes()
        first_new = self._path("first_new_before_stage_change.jpg")
        changed_stage = self._path("changed_stage_before_publish.jpg")
        real_receipt = pdf_pages_module._materialization_receipt
        real_replace = os.replace
        published: list[str] = []

        def receipt_then_mutate(plan, stage_path, content_seal=None):
            receipt = real_receipt(plan, stage_path, content_seal)
            if plan.page_index == 2:
                with open(stage_path, "r+b") as staged:
                    staged.seek(-1, os.SEEK_END)
                    last_byte = staged.read(1)
                    staged.seek(-1, os.SEEK_END)
                    staged.write(bytes([last_byte[0] ^ 1]))
            return receipt

        def record_replace(source, destination):
            if ".pdf_staging_" in os.fspath(source):
                published.append(os.path.abspath(destination))
            return real_replace(source, destination)

        with mock.patch(
            "modules.utils.pdf_pages._materialization_receipt",
            side_effect=receipt_then_mutate,
        ), mock.patch(
            "modules.utils.pdf_pages.os.replace",
            side_effect=record_replace,
        ):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(
                    pdf_path,
                    [
                        (plans[0], existing, existing_receipt),
                        (plans[1], first_new),
                        (plans[2], changed_stage),
                    ],
                )

        self.assertEqual(raised.exception.detail_code, "output_validation_failed")
        self.assertEqual(published, [os.path.abspath(first_new)])
        self.assertEqual(Path(existing).read_bytes(), existing_bytes)
        self.assertTrue(validate_materialized_page(plans[0], existing, existing_receipt))
        self.assertFalse(os.path.exists(first_new))
        self.assertFalse(os.path.exists(changed_stage))

    def test_mixed_transaction_checks_existing_receipts_before_staging(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        jpeg_plan = scan_pdf(pdf_path, "jpeg")[1][0]
        png_plan = scan_pdf(pdf_path, "png")[1][0]
        existing_jpeg = self._path("existing_receipt.jpg")
        new_png = self._path("new_after_existing.png")
        receipt = materialize_transaction(pdf_path, [(jpeg_plan, existing_jpeg)])[os.path.abspath(
            existing_jpeg
        )]
        original_jpeg = Path(existing_jpeg).read_bytes()
        materialized_formats = []
        real_materialize = pdf_pages_module._materialize_exact
        real_replace = os.replace

        def record_format(entry, plan, output_path, should_cancel=None):
            materialized_formats.append(plan.import_format)
            return real_materialize(entry, plan, output_path, should_cancel)

        def fail_new_png(source, destination):
            if ".pdf_staging_" in os.fspath(source) and os.path.abspath(destination) == new_png:
                raise OSError("injected PNG publication failure")
            return real_replace(source, destination)

        with mock.patch(
            "modules.utils.pdf_pages._materialize_exact",
            side_effect=record_format,
        ), mock.patch(
            "modules.utils.pdf_pages.os.replace",
            side_effect=fail_new_png,
        ), mock.patch(
            "modules.utils.pdf_pages._jpeg_bytes",
            wraps=pdf_pages_module._jpeg_bytes,
        ) as jpeg_encoder:
            with self.assertRaises(PdfImportError):
                materialize_transaction(
                    pdf_path,
                    [
                        (jpeg_plan, existing_jpeg, receipt),
                        (png_plan, new_png),
                    ],
                )
            self.assertEqual(materialized_formats, ["png"])
            self.assertEqual(jpeg_encoder.call_count, 0)
            self.assertEqual(Path(existing_jpeg).read_bytes(), original_jpeg)
            self.assertFalse(os.path.exists(new_png))

            forged_jpeg = self._path("forged_existing_receipt.jpg")
            Image.new("RGB", (120, 80), (220, 20, 20)).save(
                forged_jpeg,
                "JPEG",
                quality=100,
                subsampling=0,
            )
            forged = Path(forged_jpeg).read_bytes()
            materialized_formats.clear()
            with self.assertRaises(PdfImportError):
                materialize_transaction(
                    pdf_path,
                    [
                        (jpeg_plan, forged_jpeg, receipt),
                        (png_plan, new_png),
                    ],
                )
            self.assertEqual(materialized_formats, [])
            self.assertEqual(Path(forged_jpeg).read_bytes(), forged)
            self.assertFalse(os.path.exists(new_png))

    def test_concurrent_formats_share_pdf_handles_and_materialize_separately(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        with ThreadPoolExecutor(max_workers=2) as executor:
            format_futures = {
                import_format: executor.submit(scan_pdf, pdf_path, import_format)
                for import_format in ("png", "jpeg")
            }
            plans = {
                import_format: future.result()[1][0]
                for import_format, future in format_futures.items()
            }
            outputs = {
                "png": self._path("concurrent_format.png"),
                "jpeg": self._path("concurrent_format.jpg"),
            }
            materialize_futures = [
                executor.submit(
                    materialize_transaction,
                    pdf_path,
                    [(plans[import_format], outputs[import_format])],
                )
                for import_format in ("png", "jpeg")
            ]
            for future in materialize_futures:
                future.result()

        self.assertEqual(len(_PDF_CACHE), 1)
        self.assertTrue(validate_materialized_page(plans["png"], outputs["png"]))
        self.assertTrue(validate_materialized_page(plans["jpeg"], outputs["jpeg"]))

    def test_cache_clear_waits_for_mixed_format_transaction(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        plans = {
            import_format: scan_pdf(pdf_path, import_format)[1][0]
            for import_format in ("png", "jpeg")
        }
        entered = threading.Event()
        release = threading.Event()
        close_started = threading.Event()
        real_materialize = pdf_pages_module._materialize_exact
        real_close = pdf_pages_module.close_pdf_cache

        def paused_materialize(entry, plan, output_path, should_cancel=None):
            if not entered.is_set():
                entered.set()
                self.assertTrue(release.wait(timeout=5))
            return real_materialize(entry, plan, output_path, should_cancel)

        def close_cache(path=None):
            close_started.set()
            return real_close(path)

        outputs = {
            "png": self._path("clear_transaction.png"),
            "jpeg": self._path("clear_transaction.jpg"),
        }
        with mock.patch(
            "modules.utils.pdf_pages._materialize_exact",
            side_effect=paused_materialize,
        ), mock.patch(
            "modules.utils.pdf_pages.close_pdf_cache",
            side_effect=close_cache,
        ):
            with ThreadPoolExecutor(max_workers=2) as executor:
                transaction = executor.submit(
                    materialize_transaction,
                    pdf_path,
                    [
                        (plans["png"], outputs["png"]),
                        (plans["jpeg"], outputs["jpeg"]),
                    ],
                )
                self.assertTrue(entered.wait(timeout=5))
                close = executor.submit(pdf_pages_module.close_pdf_cache, pdf_path)
                try:
                    self.assertTrue(close_started.wait(timeout=5))
                    self.assertFalse(close.done())
                finally:
                    release.set()
                receipts = transaction.result(timeout=5)
                close.result(timeout=5)

        self.assertTrue(os.path.isfile(outputs["png"]))
        self.assertTrue(os.path.isfile(outputs["jpeg"]))
        self.assertIn(os.path.abspath(outputs["jpeg"]), receipts)
        self.assertTrue(
            validate_materialized_page(
                plans["jpeg"],
                outputs["jpeg"],
                receipts[os.path.abspath(outputs["jpeg"])],
            )
        )

    def test_alpha_and_16_bit_images_force_render(self) -> None:
        alpha_path = self._path("alpha.png")
        Image.new("RGBA", (64, 48), (1, 2, 3, 128)).save(alpha_path)
        alpha_pdf = self._path("alpha_image.pdf")
        Path(alpha_pdf).write_bytes(img2pdf.convert(alpha_path))
        self.assertEqual(scan_pdf(alpha_pdf)[1][0].strategy, "render")
        close_pdf_cache(alpha_pdf)

        high_bit_path = self._path("high_bit.png")
        samples = b"".join(value.to_bytes(2, "little") for value in range(64 * 48))
        Image.frombytes("I;16", (64, 48), samples).save(high_bit_path)
        high_bit_pdf = self._path("high_bit.pdf")
        Path(high_bit_pdf).write_bytes(img2pdf.convert(high_bit_path))
        high_bit_plan = scan_pdf(high_bit_pdf)[1][0]
        self.assertEqual(high_bit_plan.strategy, "render")
        high_bit_output = self._path("high_bit_render.png")
        materialize_page(high_bit_pdf, high_bit_plan, high_bit_output)
        self._assert_working_image_contract(high_bit_output)

    def test_rotation_forces_pdfium_rgb_render(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")
        rotated = self._path("rotated.pdf")

        def rotate(pdf) -> None:
            pdf.pages[0].obj["/Rotate"] = 90

        self._rewrite_pdf(source, rotated, rotate)
        _identity, plans = scan_pdf(rotated)
        self.assertEqual(plans[0].strategy, "render")
        self.assertEqual(plans[0].extension, ".png")

        output = self._path("rotated.png")
        materialize_page(rotated, plans[0], output)
        with Image.open(output) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, plans[0].render_size)

    def test_nonopaque_extgstate_forces_render(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")
        altered = self._path("alpha.pdf")

        def add_alpha(pdf) -> None:
            page = pdf.pages[0]
            resources = page.obj["/Resources"]
            resources["/ExtGState"] = pikepdf.Dictionary(
                GSalpha=pikepdf.Dictionary(
                    Type=pikepdf.Name("/ExtGState"),
                    BM=pikepdf.Name("/Normal"),
                    CA=1,
                    ca=0.99,
                )
            )
            original = page.obj["/Contents"]
            prefix = pdf.make_stream(b"q /GSalpha gs\n")
            suffix = pdf.make_stream(b"Q\n")
            page.obj["/Contents"] = pikepdf.Array([prefix, original, suffix])

        self._rewrite_pdf(source, altered, add_alpha)
        _identity, plans = scan_pdf(altered)
        self.assertEqual(plans[0].strategy, "render")

    def test_only_opaque_normal_extgstate_is_direct(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")

        def write_variant(name: str, state: pikepdf.Dictionary) -> str:
            destination = self._path(f"extgstate_{name}.pdf")

            def add_state(pdf) -> None:
                page = pdf.pages[0]
                page.obj["/Resources"]["/ExtGState"] = pikepdf.Dictionary(
                    GScheck=state
                )
                page.obj["/Contents"] = pikepdf.Array(
                    [
                        pdf.make_stream(b"q /GScheck gs\n"),
                        page.obj["/Contents"],
                        pdf.make_stream(b"Q\n"),
                    ]
                )

            return self._rewrite_pdf(source, destination, add_state)

        opaque = pikepdf.Dictionary(
            Type=pikepdf.Name("/ExtGState"),
            BM=pikepdf.Name("/Normal"),
            CA=1,
            ca=1,
            SMask=pikepdf.Name("/None"),
        )
        self.assertEqual(scan_pdf(write_variant("opaque", opaque))[1][0].strategy, "native")
        close_pdf_cache()

        unsafe_states = {
            "blend": pikepdf.Dictionary(BM=pikepdf.Name("/Multiply")),
            "overprint": pikepdf.Dictionary(OP=True),
            "unknown": pikepdf.Dictionary(FL=1),
        }
        for name, state in unsafe_states.items():
            with self.subTest(name=name):
                self.assertEqual(
                    scan_pdf(write_variant(name, state))[1][0].strategy,
                    "render",
                )
                close_pdf_cache()

    def test_masks_special_colors_and_composition_force_render(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")

        def mutate_image(mutator):
            def apply(pdf) -> None:
                stream = next(iter(pdf.pages[0].images.values()))
                mutator(pdf, stream)

            return apply

        variants = {
            "mask": mutate_image(
                lambda _pdf, stream: stream.__setitem__(
                    "/Mask", pikepdf.Array([0, 0, 0, 0, 0, 0])
                )
            ),
            "decode": mutate_image(
                lambda _pdf, stream: stream.__setitem__(
                    "/Decode", pikepdf.Array([1, 0, 1, 0, 1, 0])
                )
            ),
            "optional_content": mutate_image(
                lambda _pdf, stream: stream.__setitem__(
                    "/OC",
                    pikepdf.Dictionary(
                        Type=pikepdf.Name("/OCG"),
                        Name=pikepdf.String("Layer"),
                    ),
                )
            ),
            "render_intent": mutate_image(
                lambda _pdf, stream: stream.__setitem__(
                    "/Intent", pikepdf.Name("/Perceptual")
                )
            ),
            "unknown_image_key": mutate_image(
                lambda _pdf, stream: stream.__setitem__("/CustomEffect", True)
            ),
            "clip": lambda pdf: _prepend_content(
                pdf, b"q 0 0 10 10 re W n\n", b"Q\n"
            ),
            "shear": lambda pdf: _prepend_content(
                pdf, b"q 1 0.1 0 1 0 0 cm\n", b"Q\n"
            ),
            "flip": lambda pdf: _prepend_content(
                pdf, b"q -1 0 0 1 120 0 cm\n", b"Q\n"
            ),
            "text": lambda pdf: _prepend_content(pdf, b"BT ET\n", b""),
            "annotation": lambda pdf: pdf.pages[0].obj.__setitem__(
                "/Annots",
                pikepdf.Array(
                    [
                        pdf.make_indirect(
                            pikepdf.Dictionary(
                                Type=pikepdf.Name("/Annot"),
                                Subtype=pikepdf.Name("/Text"),
                                Rect=pikepdf.Array([0, 0, 1, 1]),
                            )
                        )
                    ]
                ),
            ),
            "two_images": _append_duplicate_image,
            "page_group": lambda pdf: pdf.pages[0].obj.__setitem__(
                "/Group",
                pikepdf.Dictionary(S=pikepdf.Name("/Transparency")),
            ),
        }
        for name, mutator in variants.items():
            with self.subTest(name=name):
                destination = self._path(f"unsafe_{name}.pdf")
                self._rewrite_pdf(source, destination, mutator)
                self.assertEqual(scan_pdf(destination)[1][0].strategy, "render")
                close_pdf_cache()

        palette_path = self._path("palette.png")
        Image.new("P", (64, 48), 1).save(palette_path)
        palette_pdf = self._path("palette.pdf")
        Path(palette_pdf).write_bytes(img2pdf.convert(palette_path))
        self.assertEqual(scan_pdf(palette_pdf)[1][0].strategy, "render")

    def test_vector_paint_forces_render_without_dropping_page(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")
        altered = self._path("vector.pdf")

        def add_vector(pdf) -> None:
            page = pdf.pages[0]
            vector = pdf.make_stream(b"0 0 0 rg 0 0 3 3 re f\n")
            page.obj["/Contents"] = pikepdf.Array([page.obj["/Contents"], vector])

        self._rewrite_pdf(source, altered, add_vector)
        _identity, plans = scan_pdf(altered)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].strategy, "render")

    def test_blank_page_materializes_as_one_rgb_image(self) -> None:
        pdf_path = self._path("blank.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page(page_size=(72, 72))
            pdf.save(pdf_path)
        _identity, plans = scan_pdf(pdf_path)
        self.assertEqual(len(plans), 1)
        self.assertEqual(plans[0].strategy, "render")
        output = self._path("blank.png")
        materialize_page(pdf_path, plans[0], output)
        with Image.open(output) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (600, 600))

    def test_zero_page_pdf_is_not_treated_as_readable(self) -> None:
        pdf_path = self._path("zero_pages.pdf")
        with pikepdf.new() as pdf:
            pdf.save(pdf_path)

        with self.assertRaises(PdfImportError) as raised:
            scan_pdf(pdf_path)

        self.assertEqual(raised.exception.code, "PDF_PAGE_PLAN_FAILED")
        self.assertIsNone(raised.exception.page_index)

    def test_cropbox_mismatch_forces_render(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")
        cropped = self._path("cropped.pdf")

        def crop(pdf) -> None:
            media = [float(value) for value in pdf.pages[0].obj["/MediaBox"]]
            media[2] -= 1
            pdf.pages[0].obj["/CropBox"] = pikepdf.Array(media)

        self._rewrite_pdf(source, cropped, crop)
        self.assertEqual(scan_pdf(cropped)[1][0].strategy, "render")

    def test_password_protected_pdf_reports_stable_error(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")
        encrypted = self._path("encrypted.pdf")
        with pikepdf.open(source) as pdf:
            pdf.save(
                encrypted,
                encryption=pikepdf.Encryption(owner="owner", user="reader", R=6),
            )

        with self.assertRaises(PdfImportError) as raised:
            scan_pdf(encrypted)
        self.assertEqual(raised.exception.code, "PDF_PASSWORD_REQUIRED")
        self.assertEqual(raised.exception.detail_code, "password_required")
        self.assertNotIn(encrypted, str(raised.exception))

    def test_malformed_pdf_reports_sanitized_plan_error(self) -> None:
        malformed = self._path("malformed.pdf")
        Path(malformed).write_bytes(b"%PDF-1.7\nnot a valid document")
        with self.assertRaises(PdfImportError) as raised:
            scan_pdf(malformed)
        self.assertEqual(raised.exception.code, "PDF_PAGE_PLAN_FAILED")
        self.assertEqual(raised.exception.detail_code, "page_scan_failed")
        self.assertNotIn(malformed, str(raised.exception))

    def test_file_page_object_form_and_user_unit_limits_are_typed(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")

        with mock.patch("modules.utils.pdf_pages.PDF_FILE_SIZE_LIMIT", 0):
            with self.assertRaises(PdfImportError) as raised:
                scan_pdf(source)
        self.assertEqual(raised.exception.detail_code, "file_size_limit")

        close_pdf_cache()
        with mock.patch("modules.utils.pdf_pages.PDF_PAGE_COUNT_LIMIT", 0):
            with self.assertRaises(PdfImportError) as raised:
                scan_pdf(source)
        self.assertEqual(raised.exception.detail_code, "page_count_limit")

        invalid_user_unit = self._path("invalid_user_unit.pdf")
        self._rewrite_pdf(
            source,
            invalid_user_unit,
            lambda pdf: pdf.pages[0].obj.__setitem__("/UserUnit", 0),
        )
        with self.assertRaises(PdfImportError) as raised:
            scan_pdf(invalid_user_unit)
        self.assertEqual(raised.exception.detail_code, "invalid_user_unit")

        duplicate = self._path("object_limit.pdf")
        self._rewrite_pdf(source, duplicate, _append_duplicate_image)
        with mock.patch("modules.utils.pdf_pages.PDF_OBJECT_COUNT_LIMIT", 1):
            with self.assertRaises(PdfImportError) as raised:
                scan_pdf(duplicate)
        self.assertEqual(raised.exception.detail_code, "object_count_limit")

        import pypdfium2.raw as pdfium_c

        form = SimpleNamespace(type=pdfium_c.FPDF_PAGEOBJ_FORM, level=14)
        page = SimpleNamespace(get_objects=lambda max_depth: [form])
        with mock.patch.object(pdfium_c, "FPDFFormObj_CountObjects", return_value=1):
            with self.assertRaises(PdfImportError) as raised:
                _page_objects(page)
        self.assertEqual(raised.exception.detail_code, "form_depth_limit")

    def test_engine_page_count_mismatch_is_typed(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")

        class MismatchedPdfiumDocument:
            def __init__(self, _path) -> None:
                pass

            def init_forms(self) -> None:
                pass

            def __len__(self) -> int:
                return 2

            def close(self) -> None:
                pass

        with mock.patch("pypdfium2.PdfDocument", MismatchedPdfiumDocument):
            with self.assertRaises(PdfImportError) as raised:
                scan_pdf(source)

        self.assertEqual(raised.exception.code, "PDF_PAGE_PLAN_FAILED")
        self.assertEqual(raised.exception.detail_code, "page_count_mismatch")

    def test_pdfium_form_initialization_failure_is_fail_closed(self) -> None:
        source, _images = self._image_pdf(image_format="JPEG")

        class FormInitFailureDocument:
            def __init__(self, _path) -> None:
                pass

            def init_forms(self) -> None:
                raise RuntimeError("private parser detail")

            def close(self) -> None:
                pass

        with mock.patch("pypdfium2.PdfDocument", FormInitFailureDocument):
            with self.assertRaises(PdfImportError) as raised:
                scan_pdf(source)

        self.assertEqual(raised.exception.code, "PDF_PAGE_PLAN_FAILED")
        self.assertEqual(raised.exception.detail_code, "page_scan_failed")
        self.assertNotIn("private parser detail", str(raised.exception))

    def test_changed_source_invalidates_existing_plan(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        _identity, plans = scan_pdf(pdf_path)
        close_pdf_cache(pdf_path)
        with open(pdf_path, "ab") as output:
            output.write(b"\n")

        with self.assertRaises(PdfImportError) as raised:
            materialize_page(pdf_path, plans[0], self._path("changed.jpg"))
        self.assertEqual(raised.exception.code, "PDF_SOURCE_CHANGED")

    def test_plan_schema_mismatch_is_rejected(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = replace(scan_pdf(pdf_path)[1][0], schema_version=0)

        with self.assertRaises(PdfImportError) as raised:
            materialize_page(pdf_path, plan, self._path("schema.jpg"))

        self.assertEqual(raised.exception.code, "PDF_SOURCE_CHANGED")
        self.assertEqual(raised.exception.detail_code, "plan_schema_mismatch")

    def test_modified_plan_is_rejected_against_canonical_scan(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]
        modified = replace(plan, encoded_sha256="0" * 64)

        with self.assertRaises(PdfImportError) as raised:
            materialize_page(pdf_path, modified, self._path("modified.jpg"))

        self.assertEqual(raised.exception.code, "PDF_SOURCE_CHANGED")
        self.assertEqual(raised.exception.detail_code, "plan_source_mismatch")

    def test_transaction_publish_failure_removes_only_new_outputs(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=3)
        _identity, plans = scan_pdf(pdf_path)
        outputs = [self._path(f"out_{index}.jpg") for index in range(3)]
        real_replace = os.replace
        publish_calls = 0

        def fail_second_publish(source: str, destination: str) -> None:
            nonlocal publish_calls
            if ".pdf_staging_" in source:
                publish_calls += 1
                if publish_calls == 2:
                    raise OSError("injected publish failure")
            real_replace(source, destination)

        with mock.patch(
            "modules.utils.pdf_pages.os.replace", side_effect=fail_second_publish
        ):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(pdf_path, list(zip(plans, outputs)))

        self.assertEqual(raised.exception.detail_code, "publish_failed")
        self.assertTrue(all(not os.path.exists(path) for path in outputs))
        self.assertTrue(os.path.isfile(pdf_path))

    def test_transaction_rejects_modified_nonfirst_plan(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        plans = scan_pdf(pdf_path)[1]
        modified = replace(plans[1], encoded_sha256="0" * 64)
        outputs = [self._path("first.jpg"), self._path("second.jpg")]

        with self.assertRaises(PdfImportError) as raised:
            materialize_transaction(pdf_path, [(plans[0], outputs[0]), (modified, outputs[1])])

        self.assertEqual(raised.exception.code, "PDF_SOURCE_CHANGED")
        self.assertTrue(all(not os.path.exists(path) for path in outputs))

    def test_transaction_does_not_reject_from_estimated_disk_space(self) -> None:
        pdf_path, images = self._image_pdf(image_format="JPEG")
        _identity, plans = scan_pdf(pdf_path)
        output = self._path("materialized.jpg")
        with mock.patch(
            "modules.utils.pdf_pages.shutil.disk_usage",
            side_effect=AssertionError("transaction must not estimate free disk space"),
        ):
            materialize_transaction(pdf_path, [(plans[0], output)])

        self.assertEqual(Path(output).read_bytes(), Path(images[0]).read_bytes())

    def test_disk_space_error_classifier_handles_nested_platform_codes(self) -> None:
        quota_error = OSError(getattr(errno, "EDQUOT", errno.ENOSPC), "quota exceeded")
        wrapped = PdfImportError(
            "PDF_PAGE_MATERIALIZATION_FAILED", detail_code="native_validation_failed"
        )
        wrapped.__cause__ = quota_error
        self.assertTrue(pdf_pages_module._is_disk_space_error(wrapped))

        for winerror in (39, 112):
            with self.subTest(winerror=winerror):
                windows_error = OSError("disk full")
                windows_error.winerror = winerror
                self.assertTrue(pdf_pages_module._is_disk_space_error(windows_error))

        self.assertFalse(
            pdf_pages_module._is_disk_space_error(
                OSError(errno.EACCES, "permission denied")
            )
        )

    def test_transaction_actual_disk_full_preserves_source_and_destination(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]
        output = self._path("disk_full.jpg")
        real_open = open

        def fail_staging_write(path, mode="r", *args, **kwargs):
            if ".pdf_staging_" in os.fspath(path) and "w" in mode:
                raise OSError(errno.ENOSPC, "injected disk full")
            return real_open(path, mode, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fail_staging_write):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(pdf_path, [(plan, output)])

        self.assertEqual(raised.exception.code, "PDF_DISK_SPACE_INSUFFICIENT")
        self.assertEqual(raised.exception.detail_code, "disk_space_insufficient")
        self.assertTrue(raised.exception.retryable)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertFalse(os.path.exists(output))
        self.assertFalse(any(Path(self.temp_dir).glob(".pdf_staging_*")))

    def test_transaction_disk_full_during_seal_check_is_typed(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]
        output = self._path("seal_disk_full.jpg")
        real_open = open
        stage_reads = 0

        def fail_seal_read(path, mode="r", *args, **kwargs):
            nonlocal stage_reads
            if ".pdf_staging_" in os.fspath(path) and mode == "rb":
                stage_reads += 1
                if stage_reads == 2:
                    raise OSError(errno.ENOSPC, "injected disk full during seal check")
            return real_open(path, mode, *args, **kwargs)

        with mock.patch("builtins.open", side_effect=fail_seal_read):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(pdf_path, [(plan, output)])

        self.assertEqual(raised.exception.code, "PDF_DISK_SPACE_INSUFFICIENT")
        self.assertEqual(raised.exception.detail_code, "disk_space_insufficient")
        self.assertTrue(raised.exception.retryable)
        self.assertEqual(stage_reads, 2)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertFalse(os.path.exists(output))
        self.assertFalse(any(Path(self.temp_dir).glob(".pdf_staging_*")))

    def test_transaction_disk_full_while_creating_staging_is_typed(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]
        output = self._path("staging_disk_full.jpg")

        with mock.patch(
            "modules.utils.pdf_pages.tempfile.mkdtemp",
            side_effect=OSError(errno.ENOSPC, "injected disk full"),
        ):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(pdf_path, [(plan, output)])

        self.assertEqual(raised.exception.code, "PDF_DISK_SPACE_INSUFFICIENT")
        self.assertEqual(raised.exception.detail_code, "disk_space_insufficient")
        self.assertTrue(raised.exception.retryable)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertFalse(os.path.exists(output))

    def test_transaction_other_staging_error_is_sanitized(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]
        output = self._path("staging_denied.jpg")

        with mock.patch(
            "modules.utils.pdf_pages.tempfile.mkdtemp",
            side_effect=OSError(errno.EACCES, "injected permission denied"),
        ):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(pdf_path, [(plan, output)])

        self.assertEqual(raised.exception.code, "PDF_PAGE_MATERIALIZATION_FAILED")
        self.assertEqual(raised.exception.detail_code, "publish_failed")
        self.assertFalse(raised.exception.retryable)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertFalse(os.path.exists(output))

    def test_transaction_disk_full_during_publish_rolls_back_outputs(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        plans = scan_pdf(pdf_path)[1]
        outputs = [self._path(f"disk_full_{index}.jpg") for index in range(2)]
        real_replace = os.replace
        publish_calls = 0

        def fail_second_publish(source: str, destination: str) -> None:
            nonlocal publish_calls
            if ".pdf_staging_" in source:
                publish_calls += 1
                if publish_calls == 2:
                    raise OSError(errno.ENOSPC, "injected disk full")
            real_replace(source, destination)

        with mock.patch("modules.utils.pdf_pages.os.replace", side_effect=fail_second_publish):
            with self.assertRaises(PdfImportError) as raised:
                materialize_transaction(pdf_path, list(zip(plans, outputs)))

        self.assertEqual(raised.exception.code, "PDF_DISK_SPACE_INSUFFICIENT")
        self.assertEqual(raised.exception.detail_code, "disk_space_insufficient")
        self.assertTrue(raised.exception.retryable)
        self.assertTrue(os.path.isfile(pdf_path))
        self.assertTrue(all(not os.path.exists(path) for path in outputs))
        self.assertFalse(any(Path(self.temp_dir).glob(".pdf_staging_*")))

    def test_transaction_never_reuses_abandoned_staging_content(self) -> None:
        pdf_path, images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]
        abandoned = self._path(".pdf_staging_abandoned")
        os.makedirs(abandoned)
        Path(abandoned, "000001.jpg").write_bytes(b"untrusted stale bytes")
        output = self._path("fresh.jpg")

        materialize_transaction(pdf_path, [(plan, output)])

        self.assertEqual(Path(output).read_bytes(), Path(images[0]).read_bytes())
        self.assertEqual(
            Path(abandoned, "000001.jpg").read_bytes(), b"untrusted stale bytes"
        )

    def test_transaction_preserves_cancellation_type_and_cleans_outputs(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        _identity, plans = scan_pdf(pdf_path)
        outputs = [self._path(f"cancel_{index}.jpg") for index in range(2)]
        checks = 0

        def should_cancel() -> bool:
            nonlocal checks
            checks += 1
            return checks >= 4

        with self.assertRaises(OperationCancelledError):
            materialize_transaction(
                pdf_path,
                list(zip(plans, outputs)),
                should_cancel=should_cancel,
            )

        self.assertTrue(all(not os.path.exists(path) for path in outputs))

    def test_file_handler_preflight_keeps_unopened_pdf_pages_lazy(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=3)
        handler = FileHandler()
        prepared = handler.prepare_files([pdf_path])

        self.assertEqual(len(prepared), 3)
        self.assertTrue(os.path.isfile(prepared[0]))
        self.assertFalse(os.path.exists(prepared[1]))
        self.assertFalse(os.path.exists(prepared[2]))

        self.assertEqual(handler.preflight_for_processing(prepared), 3)
        self.assertTrue(os.path.isfile(prepared[0]))
        self.assertFalse(os.path.exists(prepared[1]))
        self.assertFalse(os.path.exists(prepared[2]))
        resource_plan = handler.image_resource_plan()
        self.assertEqual(resource_plan.page_count, 3)
        self.assertTrue(resource_plan.hard_cap_passed)

        entries = list_archive_image_entries(pdf_path)
        self.assertEqual([entry["page_index"] for entry in entries], [0, 1, 2])
        self.assertEqual([entry["ext"] for entry in entries], [".jpg"] * 3)

    def test_open_workspace_returns_first_pdf_page_before_scanning_following_pages(self) -> None:
        pdf_path, source_images = self._image_pdf(image_format="JPEG", count=3)
        events: list[dict] = []
        scanned_pages: list[int] = []
        real_scan_page = pdf_pages_module._scan_page

        def record_scan(entry, page_index: int, import_format: str):
            scanned_pages.append(page_index)
            return real_scan_page(entry, page_index, import_format)

        with mock.patch(
            "modules.utils.pdf_pages._scan_page", side_effect=record_scan
        ):
            prepared = OpenWorkspaceCoordinator.prepare_regular_files(
                events.append,
                SimpleNamespace(tr=lambda text: text),
                [pdf_path],
                "png",
            )
            self.addCleanup(prepared.cleanup)
            self.assertEqual(scanned_pages, [0, 0])
            self.assertEqual(len(prepared.file_paths), 1)
            first_path = prepared.file_paths[0]
            self.assertTrue(first_path.endswith(".jpg"))
            self.assertTrue(os.path.isfile(first_path))
            with Image.open(first_path) as first, Image.open(source_images[0]) as source:
                self.assertTrue(np.array_equal(np.asarray(first), np.asarray(source)))
            self.assertIsNotNone(prepared.first_image)
            self.assertIsNotNone(prepared.prepare_remaining)
            with self.assertRaises(OperationCancelledError):
                prepared.file_handler.preflight_for_processing(prepared.file_paths)
            self.assertFalse(prepared.file_handler.should_pre_materialize(prepared.file_paths))

            prepared.prepare_remaining()

            self.assertEqual(len(prepared.file_paths), 3)
            self.assertEqual(scanned_pages, [0, 0, 0, 1, 2])
            self.assertEqual(
                [os.path.basename(path) for path in prepared.file_paths],
                ["1.jpg", "2.jpg", "3.jpg"],
            )
            self.assertFalse(os.path.exists(prepared.file_paths[1]))
            self.assertFalse(os.path.exists(prepared.file_paths[2]))
            self.assertEqual(prepared.file_handler.preflight_for_processing(prepared.file_paths), 3)
            self.assertEqual(prepared.file_handler.pre_materialize(prepared.file_paths), 2)

    def test_bulk_materialization_completes_pending_pdf_page_plan(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        handler = FileHandler()
        self.addCleanup(handler.cleanup)

        first_paths = handler.prepare_pdf_first_page(pdf_path)

        self.assertEqual(len(first_paths), 1)
        self.assertEqual(handler.pre_materialize(), 1)
        self.assertEqual(len(handler.file_paths), 2)
        self.assertTrue(os.path.isfile(handler.file_paths[1]))

    def test_open_workspace_appends_selected_files_after_deferred_pdf_pages(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        image_path = self._path("selected.png")
        Image.new("RGB", (12, 8), (20, 40, 60)).save(image_path, "PNG")
        prepared = OpenWorkspaceCoordinator.prepare_regular_files(
            lambda _event: None,
            SimpleNamespace(tr=lambda text: text),
            [pdf_path, image_path],
            "png",
        )
        self.addCleanup(prepared.cleanup)

        self.assertEqual(len(prepared.file_paths), 1)
        prepared.prepare_remaining()

        self.assertEqual(len(prepared.file_paths), 3)
        self.assertEqual(
            [os.path.basename(path) for path in prepared.file_paths[:2]],
            ["1.jpg", "2.jpg"],
        )
        self.assertEqual(prepared.file_paths[2], image_path)

    def test_open_workspace_rejects_pdf_replaced_before_deferred_page_scan(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        prepared = OpenWorkspaceCoordinator.prepare_regular_files(
            lambda _event: None,
            SimpleNamespace(tr=lambda text: text),
            [pdf_path],
            "png",
        )
        self.addCleanup(prepared.cleanup)
        first_path = prepared.file_paths[0]
        self.assertTrue(os.path.isfile(first_path))

        replacement, _images = self._image_pdf(image_format="JPEG", count=2)
        close_pdf_cache(pdf_path)
        os.replace(replacement, pdf_path)

        with self.assertRaises(PdfImportError) as raised:
            prepared.prepare_remaining()

        self.assertEqual(raised.exception.code, "PDF_SOURCE_CHANGED")
        self.assertEqual(len(prepared.file_paths), 1)
        self.assertTrue(os.path.isfile(first_path))

    @unittest.skipUnless(features.check("jpg_2000"), "JPEG2000 codec unavailable")
    def test_open_workspace_first_ready_preserves_jp2_extension_and_bytes(self) -> None:
        pdf_path, source_images = self._image_pdf(image_format="JPEG2000", count=2)
        prepared = OpenWorkspaceCoordinator.prepare_regular_files(
            lambda _event: None,
            SimpleNamespace(tr=lambda text: text),
            [pdf_path],
            "png",
        )
        self.addCleanup(prepared.cleanup)

        self.assertEqual(len(prepared.file_paths), 1)
        self.assertTrue(prepared.file_paths[0].endswith(".jp2"))
        self.assertEqual(
            Path(prepared.file_paths[0]).read_bytes(),
            Path(source_images[0]).read_bytes(),
        )

        prepared.prepare_remaining()

        self.assertTrue(prepared.file_paths[1].endswith(".jp2"))

    def test_preflight_rechecks_source_even_when_first_page_is_ready(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        handler = FileHandler()
        prepared = handler.prepare_files([pdf_path])
        self.assertTrue(os.path.isfile(prepared[0]))

        close_pdf_cache(pdf_path)
        with open(pdf_path, "ab") as output:
            output.write(b"\n")

        with self.assertRaises(PdfImportError) as raised:
            handler.preflight_for_processing(prepared)

        self.assertEqual(raised.exception.code, "PDF_SOURCE_CHANGED")

    def test_file_handler_preflight_never_materializes_multiple_pdf_groups(self) -> None:
        first_pdf, _images = self._image_pdf(image_format="JPEG", count=2)
        first_pdf_copy = self._path("first.pdf")
        os.replace(first_pdf, first_pdf_copy)
        second_pdf, _images = self._image_pdf(image_format="JPEG", count=2)
        second_pdf_copy = self._path("second.pdf")
        os.replace(second_pdf, second_pdf_copy)
        handler = FileHandler()
        prepared = handler.prepare_files([first_pdf_copy, second_pdf_copy])
        first_lazy_page_two = prepared[1]
        second_lazy_page_two = prepared[3]
        self.assertEqual(handler.preflight_for_processing(prepared), 4)

        self.assertFalse(os.path.exists(first_lazy_page_two))
        self.assertFalse(os.path.exists(second_lazy_page_two))
        self.assertTrue(os.path.isfile(prepared[0]))
        self.assertTrue(os.path.isfile(prepared[2]))

    def test_pdf_header_preflight_does_not_validate_a_missing_materialized_page(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG", count=2)
        handler = FileHandler()
        prepared = handler.prepare_files([pdf_path])
        self.assertFalse(os.path.exists(prepared[1]))

        with mock.patch(
            "modules.utils.file_handler.validate_materialized_page",
            side_effect=AssertionError("preflight must not inspect a rendered page"),
        ):
            self.assertEqual(handler.preflight_for_processing([prepared[1]]), 1)

        self.assertFalse(os.path.exists(prepared[1]))

    def test_pdf_warnings_are_filtered_to_selected_paths(self) -> None:
        regular_pdf, _images = self._image_pdf(image_format="JPEG")
        regular_copy = self._path("regular.pdf")
        os.replace(regular_pdf, regular_copy)

        wide_image = self._path("selected_wide.jpg")
        Image.new("RGB", (25_001, 26), (20, 40, 60)).save(wide_image, "JPEG")
        wide_pdf = self._path("selected_wide.pdf")
        Path(wide_pdf).write_bytes(
            img2pdf.convert(
                wide_image,
                layout_fun=img2pdf.get_fixed_dpi_layout_fun((600, 600)),
            )
        )

        handler = FileHandler()
        prepared = handler.prepare_files([regular_copy, wide_pdf])

        self.assertEqual(handler.get_pdf_import_warnings([prepared[0]]), [])
        selected_warnings = handler.get_pdf_import_warnings([prepared[1]])
        self.assertEqual(len(selected_warnings), 1)
        self.assertEqual(selected_warnings[0]["page_number"], 1)

    def test_concurrent_transactions_publish_one_valid_page(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        _identity, plans = scan_pdf(pdf_path)
        output = self._path("concurrent.jpg")

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(materialize_transaction, pdf_path, [(plans[0], output)])
                for _ in range(2)
            ]
            for future in futures:
                future.result()

        self.assertTrue(validate_materialized_page(plans[0], output))

    def test_cache_is_limited_to_four_documents_and_close_releases_source(self) -> None:
        first_path = ""
        for index in range(5):
            image_path = self._path(f"cache_{index}.jpg")
            pdf_path = self._path(f"cache_{index}.pdf")
            Image.new("RGB", (16, 16), (index, index, index)).save(image_path, "JPEG")
            Path(pdf_path).write_bytes(img2pdf.convert(image_path))
            scan_pdf(pdf_path)
            if index == 0:
                first_path = os.path.abspath(pdf_path)

        self.assertEqual(len(_PDF_CACHE), 4)
        self.assertNotIn(first_path, {path for _schema, path in _PDF_CACHE})

        last_path = self._path("cache_4.pdf")
        close_pdf_cache(last_path)
        renamed = self._path("cache_4_renamed.pdf")
        os.replace(last_path, renamed)
        self.assertTrue(os.path.isfile(renamed))

    def test_lru_eviction_waits_for_cached_plan_borrower(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="PNG")
        source_path = self._path("borrowed.pdf")
        os.replace(pdf_path, source_path)
        scan_pdf(source_path, "png")
        entry = _PDF_CACHE[(pdf_pages_module.PDF_PAGE_PLAN_SCHEMA, os.path.abspath(source_path))]
        scan_waiting = threading.Event()
        release_scan = threading.Event()
        third_fill_done = threading.Event()

        class GateLock:
            def __init__(self) -> None:
                self._lock = threading.RLock()
                self._gated = False

            def acquire(self, *args, **kwargs):
                if (
                    not self._gated
                    and threading.current_thread().name.startswith("pdf-plan-scan")
                ):
                    self._gated = True
                    scan_waiting.set()
                    if not release_scan.wait(timeout=5):
                        raise TimeoutError("scan lock barrier timed out")
                return self._lock.acquire(*args, **kwargs)

            def release(self) -> None:
                self._lock.release()

            def __enter__(self):
                self.acquire()
                return self

            def __exit__(self, *_args) -> None:
                self.release()

        entry.lock = GateLock()
        eviction_paths = []
        for index in range(4):
            source, _ = self._image_pdf(image_format="JPEG")
            target = self._path(f"eviction_{index}.pdf")
            os.replace(source, target)
            eviction_paths.append(target)

        def fill_cache() -> None:
            for index, path in enumerate(eviction_paths):
                scan_pdf(path)
                if index == 2:
                    third_fill_done.set()

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="pdf-plan-scan") as scan_executor:
            scan_future = scan_executor.submit(scan_pdf, source_path, "jpeg")
            self.assertTrue(scan_waiting.wait(timeout=5))
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdf-eviction") as eviction_executor:
                eviction_future = eviction_executor.submit(fill_cache)
                try:
                    self.assertFalse(third_fill_done.wait(timeout=1))
                finally:
                    release_scan.set()
                self.assertEqual(scan_future.result(timeout=5)[1][0].import_format, "jpeg")
                eviction_future.result(timeout=5)

    def test_cache_close_waits_for_active_scan_and_prevents_reinsertion(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        entered = threading.Event()
        release = threading.Event()
        real_scan_page = pdf_pages_module._scan_page

        def slow_scan_page(entry, page_index, import_format):
            entered.set()
            self.assertTrue(release.wait(timeout=5))
            return real_scan_page(entry, page_index, import_format)

        with mock.patch(
            "modules.utils.pdf_pages._scan_page", side_effect=slow_scan_page
        ):
            with ThreadPoolExecutor(max_workers=2) as executor:
                scan_future = executor.submit(scan_pdf, pdf_path)
                self.assertTrue(entered.wait(timeout=5))
                close_future = executor.submit(close_pdf_cache)
                time.sleep(0.05)
                self.assertFalse(close_future.done())
                release.set()
                scan_future.result(timeout=5)
                close_future.result(timeout=5)

        self.assertEqual(len(_PDF_CACHE), 0)
        renamed = self._path("after_close.pdf")
        os.replace(pdf_path, renamed)
        self.assertTrue(os.path.isfile(renamed))

    def test_materialize_hashes_source_once_not_twice(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = scan_pdf(pdf_path)[1][0]

        with mock.patch(
            "modules.utils.pdf_pages._source_identity",
            wraps=pdf_pages_module._source_identity,
        ) as identity:
            materialize_page(pdf_path, plan, self._path("single_hash.jpg"))

        self.assertEqual(identity.call_count, 1)

    def test_render_limits_preserve_aspect_ratio_and_bound_dimensions(self) -> None:
        requested, applied, applied_dpi, capped = _render_dimensions(
            (10_000.0, 8_000.0), 1.0, 600.0
        )
        self.assertTrue(capped)
        self.assertGreater(requested[0] * requested[1], PDF_RENDER_PIXEL_LIMIT)
        self.assertLessEqual(applied[0] * applied[1], PDF_RENDER_PIXEL_LIMIT)
        self.assertLessEqual(max(applied), PDF_RENDER_LONG_SIDE_LIMIT)
        self.assertLess(applied_dpi, 600.0)
        self.assertAlmostEqual(applied[0] / applied[1], requested[0] / requested[1], places=3)

    def test_cap_warning_payload_is_sanitized_and_one_based(self) -> None:
        pdf_path, _images = self._image_pdf(image_format="JPEG")
        plan = replace(
            scan_pdf(pdf_path)[1][0],
            page_index=2,
            cap_applied=True,
            requested_size=(30_000, 20_000),
            render_size=(12_247, 8_165),
        )

        self.assertEqual(
            plan.warning_payload(),
            {
                "code": "PDF_RESOURCE_LIMIT",
                "page_number": 3,
                "requested_width": 30_000,
                "requested_height": 20_000,
                "applied_width": 12_247,
                "applied_height": 8_165,
            },
        )

    def test_native_candidate_above_long_side_cap_becomes_render_plan(self) -> None:
        image_path = self._path("wide.jpg")
        Image.new("RGB", (25_001, 26), (20, 40, 60)).save(image_path, "JPEG")
        pdf_path = self._path("wide.pdf")
        Path(pdf_path).write_bytes(
            img2pdf.convert(
                image_path,
                layout_fun=img2pdf.get_fixed_dpi_layout_fun((600, 600)),
            )
        )

        with mock.patch(
            "modules.utils.pdf_pages._native_candidate",
            side_effect=AssertionError("capped native input must not be decoded during scan"),
        ):
            plan = scan_pdf(pdf_path)[1][0]

        self.assertEqual(plan.strategy, "render")
        self.assertTrue(plan.cap_applied)
        self.assertGreater(plan.requested_size[0], PDF_RENDER_LONG_SIDE_LIMIT)
        self.assertLessEqual(plan.render_size[0], PDF_RENDER_LONG_SIDE_LIMIT)
        self.assertEqual(plan.warning_payload()["page_number"], 1)

    def test_render_limit_boundaries_are_inclusive(self) -> None:
        exact_pixels = _render_dimensions((1200.0, 1200.0), 1.0, 600.0)
        over_pixels = _render_dimensions((1200.12, 1200.0), 1.0, 600.0)
        exact_side = _render_dimensions((3000.0, 120.0), 1.0, 600.0)
        over_side = _render_dimensions((3000.12, 120.0), 1.0, 600.0)

        self.assertEqual(exact_pixels[0], (10_000, 10_000))
        self.assertFalse(exact_pixels[3])
        self.assertTrue(over_pixels[3])
        self.assertEqual(exact_side[0], (25_000, 1_001))
        self.assertFalse(exact_side[3])
        self.assertTrue(over_side[3])

    def test_render_fallback_is_serial_across_documents(self) -> None:
        paths = []
        plans = []
        for index in range(2):
            path = self._path(f"blank_{index}.pdf")
            with pikepdf.new() as pdf:
                pdf.add_blank_page(page_size=(72, 72))
                pdf.save(path)
            paths.append(path)
            plans.append(scan_pdf(path)[1][0])

        class ProbeSemaphore:
            def __init__(self) -> None:
                self._semaphore = threading.Semaphore(1)
                self._lock = threading.Lock()
                self.active = 0
                self.peak = 0

            def __enter__(self):
                self._semaphore.acquire()
                with self._lock:
                    self.active += 1
                    self.peak = max(self.peak, self.active)
                time.sleep(0.03)
                return self

            def __exit__(self, *_args):
                with self._lock:
                    self.active -= 1
                self._semaphore.release()

        probe = ProbeSemaphore()
        with mock.patch("modules.utils.pdf_pages._RENDER_SEMAPHORE", probe):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [
                    executor.submit(
                        materialize_page,
                        path,
                        plan,
                        self._path(f"rendered_{index}.png"),
                    )
                    for index, (path, plan) in enumerate(zip(paths, plans))
                ]
                for future in futures:
                    future.result()

        self.assertEqual(probe.peak, 1)

    def test_cancel_while_waiting_for_render_prevents_render_start(self) -> None:
        pdf_path = self._path("cancel_render.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page(page_size=(72, 72))
            pdf.save(pdf_path)
        plan = scan_pdf(pdf_path)[1][0]
        output = self._path("cancel_render.png")

        class CancellationGate:
            entered = False

            def __enter__(self):
                self.entered = True
                return self

            def __exit__(self, *_args):
                return False

        gate = CancellationGate()
        with mock.patch("modules.utils.pdf_pages._RENDER_SEMAPHORE", gate):
            with self.assertRaises(OperationCancelledError):
                materialize_transaction(
                    pdf_path,
                    [(plan, output)],
                    should_cancel=lambda: gate.entered,
                )

        self.assertTrue(gate.entered)
        self.assertFalse(os.path.exists(output))

    def test_effective_dpi_uses_user_unit_and_five_percent_area_boundary(self) -> None:
        def image(bounds, matrix, pixels):
            return SimpleNamespace(
                get_bounds=lambda: bounds,
                get_matrix=lambda: SimpleNamespace(get=lambda: matrix),
                get_px_size=lambda: pixels,
            )

        page = (0.0, 0.0, 100.0, 100.0)
        below_threshold = image((0.0, 0.0, 49.0, 10.0), (10, 0, 0, 10, 0, 0), (1000, 1000))
        at_threshold = image((0.0, 0.0, 50.0, 10.0), (10, 0, 0, 10, 0, 0), (1000, 1000))

        self.assertEqual(_requested_dpi([below_threshold], page, 2.0), 600.0)
        self.assertEqual(_requested_dpi([at_threshold], page, 2.0), 3600.0)


if __name__ == "__main__":
    unittest.main()
