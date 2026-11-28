from __future__ import annotations

import logging
import traceback
from collections import deque
from typing import TYPE_CHECKING, Callable

from PySide6 import QtCore
from PySide6.QtCore import QCoreApplication

from app.thread_worker import GenericWorker

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from controller import ComicTranslate


class TaskRunnerController:
    def __init__(self, main: ComicTranslate):
        self.main = main
        self.operation_queue = deque()
        self.is_processing_queue = False
        self._queue_generation = 0
        self._current_operation = None

    def run_threaded(
        self,
        callback: Callable,
        result_callback: Callable = None,
        error_callback: Callable = None,
        finished_callback: Callable = None,
        *args,
        _discarded_callback: Callable = None,
        **kwargs,
    ):
        return self._queue_operation(
            callback,
            result_callback,
            error_callback,
            finished_callback,
            *args,
            _discarded_callback=_discarded_callback,
            **kwargs,
        )

    def run_threaded_with_progress(
        self,
        callback: Callable,
        progress_callback: Callable,
        result_callback: Callable = None,
        error_callback: Callable = None,
        finished_callback: Callable = None,
        *args,
        _discarded_callback: Callable = None,
        **kwargs,
    ):
        operation = {
            "callback": callback,
            "progress_callback": progress_callback,
            "inject_progress": True,
            "result_callback": result_callback,
            "error_callback": error_callback,
            "finished_callback": finished_callback,
            "_discarded_callback": _discarded_callback,
            "args": args,
            "kwargs": kwargs,
        }
        self.operation_queue.append(operation)
        if not self.is_processing_queue:
            self._process_next_operation(self._queue_generation)

    def _queue_operation(
        self,
        callback: Callable,
        result_callback: Callable = None,
        error_callback: Callable = None,
        finished_callback: Callable = None,
        *args,
        _discarded_callback: Callable = None,
        **kwargs,
    ):
        operation = {
            "callback": callback,
            "progress_callback": None,
            "inject_progress": False,
            "result_callback": result_callback,
            "error_callback": error_callback,
            "finished_callback": finished_callback,
            "_discarded_callback": _discarded_callback,
            "args": args,
            "kwargs": kwargs,
        }

        self.operation_queue.append(operation)
        if not self.is_processing_queue:
            self._process_next_operation(self._queue_generation)

    def _process_next_operation(self, queue_generation: int):
        if queue_generation != self._queue_generation:
            return

        if not self.operation_queue:
            self.is_processing_queue = False
            return

        self.is_processing_queue = True
        operation = self.operation_queue.popleft()
        self._current_operation = operation

        def enhanced_finished_callback():
            # 호출자가 준 콜백이 예외를 던져도 큐는 계속 진행해야 한다. 그렇지
            # 않으면 이후 모든 작업이 이미 끝난 작업 뒤에서 대기한다. 예외는 Qt
            # 이벤트 루프로 빠져나가면 유실되고 프로세스를 죽일 수 있으므로 로그로
            # 만 남긴다.
            try:
                if operation["finished_callback"]:
                    operation["finished_callback"]()
            except Exception:
                logger.exception("Finished callback failed for a queued operation.")
            finally:
                if self._current_operation is operation:
                    self._current_operation = None
                QtCore.QTimer.singleShot(
                    0,
                    self.main,
                    lambda: self._process_next_operation(queue_generation),
                )

        def enhanced_error_callback(error_tuple):
            try:
                if operation["error_callback"]:
                    operation["error_callback"](error_tuple)
            except Exception:
                logger.exception("Error callback failed for a queued operation.")

        def enhanced_result_callback(result):
            if operation["result_callback"]:
                operation["result_callback"](result)

        try:
            self._execute_single_operation(
                operation["callback"],
                enhanced_result_callback,
                enhanced_error_callback,
                enhanced_finished_callback,
                *operation["args"],
                _progress_callback=operation.get("progress_callback"),
                _inject_progress=bool(operation.get("inject_progress")),
                _queue_generation=queue_generation,
                **operation["kwargs"],
            )
        except Exception as exc:
            logger.exception("Failed to submit a queued operation.")
            error_tuple = (type(exc), exc, traceback.format_exc())

            def settle_submit_failure() -> None:
                enhanced_error_callback(error_tuple)
                enhanced_finished_callback()

            QtCore.QTimer.singleShot(0, self.main, settle_submit_failure)

    def _execute_single_operation(
        self,
        callback: Callable,
        result_callback: Callable = None,
        error_callback: Callable = None,
        finished_callback: Callable = None,
        *args,
        _progress_callback: Callable = None,
        _inject_progress: bool = False,
        _queue_generation: int | None = None,
        **kwargs,
    ):
        if _inject_progress:
            worker = GenericWorker(
                lambda: callback(worker.signals.progress.emit, *args, **kwargs)
            )
        else:
            worker = GenericWorker(callback, *args, **kwargs)

        def _clear_current_worker() -> None:
            if getattr(self.main, "current_worker", None) is worker:
                self.main.current_worker = None

        def deliver_result(result) -> None:
            if (
                _queue_generation is not None
                and _queue_generation != self._queue_generation
            ):
                return
            result_callback(result)

        def deliver_progress(event) -> None:
            if (
                _queue_generation is None
                or _queue_generation == self._queue_generation
            ):
                _progress_callback(dict(event or {}))

        if result_callback:
            worker.signals.result.connect(
                lambda result: QtCore.QTimer.singleShot(
                    0, self.main, lambda: deliver_result(result)
                )
            )
        if error_callback:
            worker.signals.error.connect(
                lambda error: QtCore.QTimer.singleShot(
                    0, self.main, lambda: error_callback(error)
                )
            )
        if _progress_callback:
            worker.signals.progress.connect(
                lambda event: QtCore.QTimer.singleShot(
                    0, self.main, lambda: deliver_progress(event)
                )
            )
        if finished_callback:
            worker.signals.finished.connect(
                lambda: QtCore.QTimer.singleShot(
                    0,
                    self.main,
                    lambda: (_clear_current_worker(), finished_callback())[1],
                )
            )
        else:
            worker.signals.finished.connect(
                lambda: QtCore.QTimer.singleShot(0, self.main, _clear_current_worker)
            )

        previous_worker = getattr(self.main, "current_worker", None)
        self.main.current_worker = worker
        try:
            self.main.threadpool.start(worker)
        except Exception:
            if getattr(self.main, "current_worker", None) is worker:
                self.main.current_worker = previous_worker
            raise

    def run_threaded_immediate(
        self,
        callback: Callable,
        result_callback: Callable = None,
        error_callback: Callable = None,
        finished_callback: Callable = None,
        *args,
        **kwargs,
    ):
        return self._execute_single_operation(
            callback,
            result_callback,
            error_callback,
            finished_callback,
            *args,
            **kwargs,
        )

    def clear_operation_queue(self):
        discarded_operations = list(self.operation_queue)
        self._queue_generation += 1
        self.operation_queue.clear()
        # 비운 큐에는 처리할 것이 남아 있지 않으므로 busy 플래그가 살아남으면 안
        # 된다. 남은 플래그는 이후 모든 작업을 큐에 가둔다.
        self.is_processing_queue = False
        for operation in discarded_operations:
            callback = operation.get("_discarded_callback")
            if callback:
                try:
                    callback()
                except Exception:
                    logger.exception("Discarded callback failed for a queued operation.")

    def cancel_operation(self, callback: Callable) -> bool:
        current = self._current_operation
        if current is not None and current.get("callback") is callback:
            worker = getattr(self.main, "current_worker", None)
            if worker is not None:
                worker.cancel()
            return True

        discarded = []
        remaining = deque()
        for operation in self.operation_queue:
            if operation.get("callback") is callback:
                discarded.append(operation)
            else:
                remaining.append(operation)
        if not discarded:
            return False
        self.operation_queue = remaining
        for operation in discarded:
            callback = operation.get("_discarded_callback")
            if callback:
                try:
                    callback()
                except Exception:
                    logger.exception("Discarded callback failed for a cancelled operation.")
        return True

    def cancel_current_task(self):
        if self.main.current_worker:
            self.main.current_worker.cancel()

        if self.main._batch_active:
            self.main._batch_cancel_requested = True
            self.main.cancel_button.setEnabled(False)
            self.main.progress_bar.setFormat(
                QCoreApplication.translate("Messages", "Cancelling... %p%")
            )

        self.clear_operation_queue()
        self.is_processing_queue = False

    def run_finish_only(
        self, finished_callback: Callable, error_callback: Callable = None
    ):
        def _noop():
            pass

        self._queue_operation(
            callback=_noop,
            result_callback=None,
            error_callback=error_callback,
            finished_callback=finished_callback,
        )
