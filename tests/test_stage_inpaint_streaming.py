from __future__ import annotations

import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pipeline.stage_batched_processor import (
    StageBatchedProcessor,
    StagePageContext,
)


def test_inpaint_streams_short_and_long_batches_one_page_at_a_time() -> None:
    for page_count in (10, 405):
        events: list[tuple[str, int]] = []
        arrays: list[tuple[int, weakref.ReferenceType[np.ndarray]]] = []
        peak_live_pages = 0
        current_index = -1

        def track_array(page_index: int, array: np.ndarray) -> None:
            nonlocal peak_live_pages
            arrays.append((page_index, weakref.ref(array)))
            live_pages = {
                owner for owner, reference in arrays if reference() is not None
            }
            peak_live_pages = max(peak_live_pages, len(live_pages))
            assert live_pages <= {page_index}

        processor = StageBatchedProcessor.__new__(StageBatchedProcessor)
        settings_page = SimpleNamespace(
            get_hd_strategy_settings=lambda: {"strategy": "Original"},
            get_mask_refiner_settings=lambda: {},
            get_tool_selection=lambda _tool: "LaMa",
            ui=SimpleNamespace(value_mappings={}),
        )
        processor.main_page = SimpleNamespace(
            settings_page=settings_page,
            image_ctrl=SimpleNamespace(
                mark_processing_stage=mock.Mock(),
                update_processing_summary=mock.Mock(),
            ),
        )
        processor.inpainting = SimpleNamespace(
            last_inpaint_diagnostics={},
            last_inpaint_evidence=(),
            last_inpaint_edit_mask=None,
        )
        processor._project_checkpoint_store = None
        processor._run_settings_snapshot = None
        processor._effective_export_settings = mock.Mock(return_value={})
        processor._ensure_page_state = lambda _path: {"brush_strokes": []}
        processor._raise_if_cancelled = mock.Mock()
        processor._drain_render_futures = mock.Mock()
        processor._set_current_image = mock.Mock()
        processor.emit_progress = mock.Mock()
        processor._emit_benchmark_event = mock.Mock()
        processor._sample_performance_resources = mock.Mock()
        processor._report_residue_cleanup = mock.Mock()
        processor._measure_performance = lambda **_kwargs: nullcontext()
        processor._finish_inpaint_page = mock.Mock()

        def ensure_source_image(ctx: StagePageContext) -> np.ndarray:
            nonlocal current_index
            current_index = int(ctx.image_name.rsplit("_", 1)[1].split(".")[0])
            live_pages = {
                owner for owner, reference in arrays if reference() is not None
            }
            assert not live_pages, [
                (owner, reference().shape)
                for owner, reference in arrays
                if reference() is not None
            ]
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            track_array(current_index, image)
            ctx.image = image
            events.append(("prepare", current_index))
            return image

        processor._ensure_source_image = ensure_source_image

        def inpaint_with_blocks(image: np.ndarray, *_args, **_kwargs) -> np.ndarray:
            events.append(("forward", current_index))
            output = image.copy()
            track_array(current_index, output)
            return output

        processor.inpainting.inpaint_with_blocks = inpaint_with_blocks

        def submit_render(
            ctx: StagePageContext,
            *,
            index: int,
            total_images: int,
            export_settings: dict[str, object],
        ) -> None:
            del total_images, export_settings
            events.append(("render", index))
            ctx.release_page_buffers()

        processor._submit_or_inline_render = submit_render
        processor._ensure_inpainter = mock.Mock(
            side_effect=lambda: events.append(("load", current_index))
        )

        def generate_mask(image: np.ndarray, *_args, **_kwargs) -> dict[str, np.ndarray]:
            raw_mask = np.zeros(image.shape[:2], dtype=np.uint8)
            final_mask = raw_mask.copy()
            track_array(current_index, raw_mask)
            track_array(current_index, final_mask)
            return {"raw_mask": raw_mask, "final_mask": final_mask}

        def cleanup(job) -> SimpleNamespace:
            return SimpleNamespace(
                inpaint_input_img=job.inpaint_input_img,
                mask=job.mask,
                cleanup_stats={},
                outside_before_restore=0,
                outside_after_restore=0,
            )

        pages = [
            StagePageContext(
                image_path=f"page_{index:03}.png",
                image_name=f"page_{index:03}.png",
                source_lang="Japanese",
                target_lang="Korean",
                blk_list=[SimpleNamespace(block_id=index)],
            )
            for index in range(page_count)
        ]

        with mock.patch(
            "pipeline.stage_batched_processor.get_inpainter_runtime",
            return_value={"key": "LaMa", "backend": "torch", "device": "cpu"},
        ), mock.patch(
            "pipeline.stage_batched_processor.registered_inpainter_model_identity",
            return_value={"model": "test"},
        ), mock.patch(
            "pipeline.stage_batched_processor.get_config", return_value={}
        ), mock.patch(
            "pipeline.stage_batched_processor.split_inpaint_protected_ocr_blocks",
            side_effect=lambda blocks: (list(blocks), []),
        ), mock.patch(
            "pipeline.stage_batched_processor.generate_mask",
            new=generate_mask,
        ), mock.patch(
            "pipeline.stage_batched_processor.run_inpaint_cleanup",
            new=cleanup,
        ):
            assert processor._inpaint_pages(pages)

        expected_events = []
        for index in range(page_count):
            expected_events.append(("prepare", index))
            if index == 0:
                expected_events.append(("load", index))
            expected_events.extend((("forward", index), ("render", index)))

        assert events == expected_events
        assert processor._ensure_inpainter.call_count == 1
        assert peak_live_pages == 1
        assert all(reference() is None for _, reference in arrays)
