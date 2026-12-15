from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from app.controllers import image as image_module
from app.controllers.image import ImageStateController


class _DummyCombo:
    def __init__(self, value: str) -> None:
        self._value = value

    def currentText(self) -> str:
        return self._value


class _DummyMain:
    def __init__(self) -> None:
        self.image_states: dict[str, dict] = {}
        self.s_combo = _DummyCombo("Japanese")
        self.t_combo = _DummyCombo("English")
        self.image_files: list[str] = []


class ImageStateControllerTests(unittest.TestCase):
    def test_runtime_follow_maps_batch_positions_to_current_rows(self) -> None:
        from controller import ComicTranslate

        paths = ["a/page.png", "b/page.png", "c/other.png"]
        main = SimpleNamespace(
            image_files=paths.copy(),
            selected_batch=[paths[1], paths[2]],
            curr_img_idx=0,
            webtoon_mode=False,
            _active_batch_operation_callback=object(),
            image_ctrl=mock.Mock(),
            page_list=mock.Mock(),
            image_viewer=mock.Mock(),
        )
        event = {"phase": "pipeline", "status": "running", "page_index": 0, "page_total": 2}
        load = main.image_ctrl._run_async_nav_load
        ComicTranslate._follow_runtime_page(main, event)
        load.assert_called_once_with(1, switch_page=False)

        main.image_files = [paths[2], paths[0], paths[1]]
        main.selected_batch = [paths[1]]
        event["page_total"] = 1
        ComicTranslate._follow_runtime_page(main, event)
        load.assert_called_with(2, switch_page=False)
        self.assertEqual(load.call_count, 2)

        main.image_files = [paths[2], paths[0]]
        ComicTranslate._follow_runtime_page(main, event)
        main.image_files = [paths[0], paths[1], paths[1]]
        ComicTranslate._follow_runtime_page(main, event)
        self.assertEqual(load.call_count, 2)

        main.webtoon_mode = True
        main.image_files = paths
        main.selected_batch = paths
        event.update(page_index=2, page_total=3)
        ComicTranslate._follow_runtime_page(main, event)
        main.image_viewer.scroll_to_page.assert_called_once_with(2)
        self.assertEqual(main.curr_img_idx, 2)
        self.assertEqual(event["page_index"], 2)

    def test_runtime_follow_commits_only_the_latest_ready_page(self) -> None:
        from controller import ComicTranslate

        main = SimpleNamespace(
            image_files=["1.jpg", "2.jpg", "3.jpg"],
            selected_batch=["1.jpg", "2.jpg", "3.jpg"],
            curr_img_idx=0,
            current_card="1.jpg",
            webtoon_mode=False,
            _active_batch_operation_callback=object(),
            page_list=mock.Mock(),
            image_viewer=mock.Mock(),
            threadpool=mock.Mock(),
            default_error_handler=mock.Mock(),
        )
        controller = ImageStateController.__new__(ImageStateController)
        main.image_ctrl = controller
        controller.main = main
        controller._nav_request_id = 0
        controller.invalidate_pending_nav_loads()
        controller.display_image = mock.Mock(side_effect=KeyError)
        ready = object()
        main.image_data = {}

        def display(image, index, *, switch_page=True):
            self.assertIs(image, ready)
            main.curr_img_idx = index

        controller.display_image_from_loaded = mock.Mock(side_effect=display)

        def follow(index):
            ComicTranslate._follow_runtime_page(
                main, {"phase": "pipeline", "status": "running", "page_index": index}
            )

        with mock.patch.object(image_module, "GenericWorker") as worker, mock.patch.object(
            image_module.QtCore.QTimer, "singleShot", side_effect=lambda _delay, _main, fn: fn()
        ):
            worker.side_effect = lambda _fn: mock.Mock()

            def request():
                return main.threadpool.start.call_args.args[0].signals

            def complete(signals, result=ready):
                signals.result.connect.call_args.args[0](result)

            follow(1)
            main.page_list.setCurrentRow.assert_not_called()
            second = request()
            follow(1)
            self.assertEqual(main.threadpool.start.call_count, 1)
            follow(0)
            complete(second)
            controller.display_image_from_loaded.assert_not_called()

            follow(1)
            second = request()
            follow(2)
            third = request()
            complete(second)
            complete(third, None)
            follow(2)
            request().error.connect.call_args.args[0]((OSError, None, ""))
            main.default_error_handler.assert_not_called()
            main.page_list.setCurrentRow.assert_not_called()
            self.assertEqual((main.curr_img_idx, main.current_card), (0, "1.jpg"))

            follow(2)
            third = request()
            main.image_files[2] = "4.jpg"
            complete(third)
            controller.display_image_from_loaded.assert_not_called()
            main.selected_batch[2] = "4.jpg"

            follow(1)
            second = request()
            controller._run_async_nav_load(2)
            manual = request()
            follow(1)
            self.assertIs(request(), manual)
            complete(second)
            complete(manual)
            controller.display_image_from_loaded.assert_called_once_with(ready, 2, switch_page=True)
            main.page_list.setCurrentRow.assert_not_called()

            follow(1)
            main.image_data["2.jpg"] = ready
            complete(request(), object())
            controller.display_image_from_loaded.assert_called_with(ready, 1, switch_page=False)
            main.page_list.setCurrentRow.assert_called_once_with(1)
            self.assertEqual((main.curr_img_idx, main.current_card), (1, "2.jpg"))

            follow(0)
            first = request()
            main.webtoon_mode = True
            follow(2)
            complete(first)
            self.assertEqual(controller.display_image_from_loaded.call_count, 2)
            main.image_viewer.scroll_to_page.assert_called_once_with(2)
            self.assertEqual((main.curr_img_idx, main.current_card), (2, "4.jpg"))

    def test_failed_manual_navigation_restores_the_displayed_row(self) -> None:
        main = SimpleNamespace(
            image_files=["first.png", "second.png", "third.png"],
            curr_img_idx=0,
            current_card="third.png",
            webtoon_mode=False,
            page_list=mock.Mock(),
            threadpool=mock.Mock(),
            default_error_handler=mock.Mock(),
        )
        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main
        controller._nav_request_id = 0
        controller.invalidate_pending_nav_loads()
        controller.display_image_from_loaded = mock.Mock()
        with mock.patch.object(image_module, "GenericWorker", side_effect=lambda _fn: mock.Mock()), (
            mock.patch.object(image_module.QtCore.QTimer, "singleShot", side_effect=lambda _delay, _main, fn: fn())
        ):
            controller._run_async_nav_load(1)
            old = main.threadpool.start.call_args.args[0].signals
            controller._run_async_nav_load(2)
            current = main.threadpool.start.call_args.args[0].signals
            old.result.connect.call_args.args[0](object())
            current.result.connect.call_args.args[0](None)
            main.page_list.setCurrentRow.assert_called_once_with(0)
            self.assertEqual(main.current_card, "first.png")

            controller._run_async_nav_load(1)
            current = main.threadpool.start.call_args.args[0].signals
            error = (OSError, None, "")
            current.error.connect.call_args.args[0](error)
            main.default_error_handler.assert_called_once_with(error)
            controller.display_image_from_loaded.assert_not_called()

    def test_render_refresh_keeps_pending_page_navigation(self) -> None:
        current, target = "first.png", "second.png"
        text = {"text": "synthetic"}
        for switch_page in (True, False):
            with self.subTest(switch_page=switch_page):
                main = SimpleNamespace(
                    image_files=[current, target],
                    image_data={},
                    image_states={current: {"viewer_state": {"text_items_state": [text]}}},
                    curr_img_idx=0,
                    webtoon_mode=False,
                    image_viewer=mock.Mock(),
                    text_ctrl=mock.Mock(),
                    page_list=mock.Mock(),
                    threadpool=mock.Mock(),
                    refresh_inpaint_tool_ui=mock.Mock(),
                )
                controller = ImageStateController.__new__(ImageStateController)
                controller.main = main
                controller._nav_request_id = 0
                controller.invalidate_pending_nav_loads()
                controller.load_patch_state = mock.Mock()
                controller.display_image_from_loaded = mock.Mock()
                with mock.patch.object(image_module, "GenericWorker") as worker, mock.patch.object(
                    image_module.QtCore.QTimer, "singleShot", side_effect=lambda _delay, _main, fn: fn()
                ):
                    controller._run_async_nav_load(1, switch_page=switch_page)
                    controller.on_render_state_ready(current)
                    ready = object()
                    worker.return_value.signals.result.connect.call_args.args[0](ready)
                main.image_viewer.add_text_item.assert_called_once_with(text)
                controller.display_image_from_loaded.assert_called_once_with(ready, 1, switch_page=switch_page)

    def test_first_pdf_page_is_displayed_before_remaining_plan_runs(self) -> None:
        events: list[str] = []
        first_image = SimpleNamespace(copy=lambda: object())
        prepared = SimpleNamespace(
            file_paths=["1.jpg"],
            first_image=first_image,
        )

        def prepare_remaining():
            events.append("prepare_remaining")
            prepared.file_paths.append("2.jpg")
            return ["2.jpg"]

        prepared.prepare_remaining = prepare_remaining
        main = SimpleNamespace(
            image_files=["1.jpg"],
            image_data={},
            image_history={},
            in_memory_history={},
            current_history_index={},
            page_list=SimpleNamespace(
                blockSignals=lambda _value: None,
                setCurrentRow=lambda _value: None,
            ),
            image_viewer=SimpleNamespace(
                resetTransform=lambda: None,
                fitInView=lambda: None,
            ),
            batch_report_ctrl=SimpleNamespace(refresh_action_buttons=lambda: None),
            create_undo_stack_for_path=lambda _path: None,
            mark_project_dirty=lambda: None,
            tr=lambda text: text,
        )

        def run_threaded(callback, result_callback, error_callback, **_kwargs):
            events.append("worker_started")
            try:
                result_callback(callback())
            except Exception as error:
                error_callback((type(error), error, ""))

        main.run_threaded = run_threaded
        coordinator = SimpleNamespace(
            active=True,
            progress=lambda _event: None,
            first_ready=lambda: events.append("first_ready"),
            complete=lambda: events.append("complete"),
            fail=mock.Mock(),
        )
        controller = object.__new__(ImageStateController)
        controller.main = main
        controller.save_image_state = lambda _path: None
        controller.update_image_cards = lambda: None
        controller.display_image_from_loaded = lambda *_args, **_kwargs: events.append("display")
        controller.register_loaded_image = lambda _path: None
        controller._show_pdf_import_warnings = lambda: None

        with mock.patch.object(
            image_module.QtCore.QTimer,
            "singleShot",
            side_effect=lambda _delay, _main, callback: callback(),
        ):
            controller._apply_prepared_workspace_incrementally(
                prepared,
                coordinator=coordinator,
            )

        coordinator.fail.assert_not_called()
        self.assertLess(events.index("display"), events.index("first_ready"), events)
        self.assertLess(events.index("first_ready"), events.index("prepare_remaining"))
        self.assertLess(events.index("prepare_remaining"), events.index("complete"))
        self.assertEqual(main.image_files, ["1.jpg", "2.jpg"])

    def test_apply_languages_to_paths_updates_only_selected_pages(self) -> None:
        main = _DummyMain()
        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main

        controller.ensure_page_state("page-a.png")
        controller.ensure_page_state("page-b.png")
        controller.ensure_page_state("page-c.png")

        controller.apply_languages_to_paths(
            ["page-a.png", "page-c.png"],
            "Chinese",
            "Korean",
        )

        self.assertEqual(main.image_states["page-a.png"]["source_lang"], "Chinese")
        self.assertEqual(main.image_states["page-a.png"]["target_lang"], "Korean")
        self.assertEqual(main.image_states["page-c.png"]["source_lang"], "Chinese")
        self.assertEqual(main.image_states["page-c.png"]["target_lang"], "Korean")
        self.assertEqual(main.image_states["page-b.png"]["source_lang"], "Japanese")
        self.assertEqual(main.image_states["page-b.png"]["target_lang"], "English")

    def test_sort_images_by_name_uses_requested_direction(self) -> None:
        main = _DummyMain()
        main.image_files = ["c.png", "a.png", "b.png"]
        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main

        captured: list[list[str]] = []
        controller._apply_image_order = lambda order, clear_active_sort=False: captured.append(order)
        controller._resolve_page_sort_source = lambda path: (path, "file")
        controller._safe_mtime = lambda path: 0.0

        controller.sort_images("name", "asc")
        controller.sort_images("name", "desc")

        self.assertEqual(captured[0], ["a.png", "b.png", "c.png"])
        self.assertEqual(captured[1], ["c.png", "b.png", "a.png"])

    def test_sort_images_by_date_preserves_name_tie_break(self) -> None:
        main = _DummyMain()
        main.image_files = ["b.png", "a.png", "c.png"]
        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main

        captured: list[list[str]] = []
        controller._apply_image_order = lambda order, clear_active_sort=False: captured.append(order)
        controller._resolve_page_sort_source = lambda path: (path, "file")
        mtimes = {"a.png": 10.0, "b.png": 10.0, "c.png": 5.0}
        controller._safe_mtime = lambda path: mtimes[path]

        controller.sort_images("date", "desc")
        controller.sort_images("date", "oldest")

        self.assertEqual(captured[0], ["a.png", "b.png", "c.png"])
        self.assertEqual(captured[1], ["c.png", "a.png", "b.png"])

    def test_thread_load_images_does_not_preserve_old_project_file(self) -> None:
        main = mock.Mock()
        main.project_file = "/tmp/old-project.ctpr"
        main.default_error_handler = mock.Mock()
        main.run_threaded = mock.Mock()
        main.setWindowTitle = mock.Mock()
        main.project_ctrl = mock.Mock()
        main.file_handler = mock.Mock()
        main.open_workspace_ctrl = mock.Mock()
        main.settings_page = SimpleNamespace(
            get_pdf_import_format=mock.Mock(return_value="jpeg")
        )
        main.image_data = {}
        main.image_history = {}
        main.in_memory_history = {}
        main.current_history_index = {}

        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main
        controller.clear_state = mock.Mock(
            side_effect=lambda: setattr(main, "project_file", None)
        )

        controller.thread_load_images(["folder/page.png"])

        main.project_ctrl.clear_recovery_checkpoint.assert_not_called()
        controller.clear_state.assert_not_called()
        main.settings_page.get_pdf_import_format.return_value = "png"
        prepare = main.open_workspace_ctrl.run.call_args.kwargs["prepare"]
        with mock.patch(
            "app.controllers.image.OpenWorkspaceCoordinator.prepare_regular_files"
        ) as prepare_regular_files:
            prepare(mock.Mock())
        self.assertEqual(
            prepare_regular_files.call_args.args[1:],
            (main, [os.path.abspath("folder/page.png")], "jpeg"),
        )
        commit = main.open_workspace_ctrl.run.call_args.kwargs["commit"]
        staged_handler = mock.Mock()
        prepared = mock.Mock(
            file_handler=staged_handler,
            file_paths=[os.path.abspath("folder/page.png")],
            first_image=mock.Mock(copy=lambda: object()),
        )
        controller.on_initial_image_loaded = mock.Mock()
        with mock.patch("app.controllers.image.QtCore.QTimer.singleShot") as single_shot:
            commit(prepared)

        main.project_ctrl.clear_recovery_checkpoint.assert_not_called()
        prepared.defer_success.assert_called_once()
        prepared.defer_success.call_args.args[0]()
        main.project_ctrl.clear_recovery_checkpoint.assert_called_once()
        controller.clear_state.assert_called_once()
        self.assertIs(main.file_handler, staged_handler)
        single_shot.assert_called_once()

    def test_thread_insert_passes_captured_pdf_format_to_worker(self) -> None:
        main = mock.Mock()
        main.image_files = ["existing.png"]
        main.settings_page.get_pdf_import_format.return_value = "jpeg"
        main.file_handler.prepare_files.return_value = ["new.pdf-page.jpg"]
        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main

        with mock.patch("app.controllers.image.Messages.show_busy", return_value=object()):
            controller.thread_insert(["source.pdf"])

        main.settings_page.get_pdf_import_format.return_value = "png"
        worker = main.run_threaded.call_args.args[0]
        worker()
        main.settings_page.get_pdf_import_format.assert_called_once_with()
        main.file_handler.prepare_files.assert_called_once_with(
            ["source.pdf"],
            True,
            import_format="jpeg",
        )

    def test_pdf_limit_warning_formats_page_number_and_dimensions(self) -> None:
        main = mock.Mock()
        main.file_handler.consume_pdf_import_warnings.return_value = [
            {
                "code": "PDF_RESOURCE_LIMIT",
                "page_number": 3,
                "requested_width": 100,
                "requested_height": 200,
                "applied_width": 50,
                "applied_height": 100,
            }
        ]
        controller = ImageStateController.__new__(ImageStateController)
        controller.main = main

        with mock.patch("app.controllers.image.Messages.show_warning") as warning:
            controller._show_pdf_import_warnings()

        message = warning.call_args.args[1]
        self.assertIn("Pages: 3", message)
        self.assertIn("3: 100×200 → 50×100", message)


if __name__ == "__main__":
    unittest.main()
