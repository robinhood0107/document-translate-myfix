from __future__ import annotations

import base64
import json
import subprocess
import threading
import time
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from modules.translation.gemma_runtime_contract import (
    DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
    DEFAULT_GEMMA_MODEL_VOLUME,
    GEMMA_RUNTIME_FINGERPRINT_LABEL,
    GEMMA_RUNTIME_KIND_LABEL,
    GEMMA_RUNTIME_MANIFEST_SHA_LABEL,
    GEMMA_RUNTIME_MODEL_SHA_LABEL,
    GEMMA_RUNTIME_PREPARATION_LABEL,
    GEMMA_RUNTIME_PREPARATION_VERSION,
    GEMMA_RUNTIME_VOLUME_LABEL,
)
from modules.translation.local_runtime import (
    LocalGemmaRuntimeManager,
    _GemmaVolumeNotProvisioned,
)
from modules.utils.exceptions import (
    LocalServiceConnectionError,
    LocalServiceResponseError,
    LocalServiceSetupError,
    OperationCancelledError,
)
from modules.utils.local_llama_router.contracts import (
    DEFAULT_GEMMA_ROUTER_MODEL,
    router_pair_for_engine_key,
)


class _DummyGemmaSettingsPage:
    def __init__(
        self,
        *,
        api_url: str = "http://127.0.0.1:38080/v1",
        model: str = "gemma-test.gguf",
    ) -> None:
        self._api_url = api_url
        self._model = model

    def get_credentials(self, provider: str) -> dict:
        assert provider == "Custom Local Server(Gemma)"
        return {"api_url": self._api_url, "model": self._model}


def _runtime_contract(fingerprint: str = "fingerprint-a") -> SimpleNamespace:
    compose_environment = {
        "LLAMA_CPP_IMAGE": DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
        "LLAMA_CPP_PULL_POLICY": "missing",
        "LLAMA_MODEL_FILE": "gemma-test.gguf",
        "GEMMA_MODEL_VOLUME": DEFAULT_GEMMA_MODEL_VOLUME,
        "GEMMA_RUNTIME_FINGERPRINT": fingerprint,
        "GEMMA_READY_MANIFEST_SHA256": "a" * 64,
        "GEMMA_MODEL_SHA256": "b" * 64,
        "GEMMA_PREPARATION_VERSION": str(GEMMA_RUNTIME_PREPARATION_VERSION),
    }
    return SimpleNamespace(
        fingerprint=fingerprint,
        image_ref=DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
        image_id="sha256:" + ("1" * 64),
        volume_name=DEFAULT_GEMMA_MODEL_VOLUME,
        model_name="gemma-test.gguf",
        model_sha256="b" * 64,
        ready_manifest_sha256="a" * 64,
        preparation_version=GEMMA_RUNTIME_PREPARATION_VERSION,
        command_sha256="c" * 64,
        compose_file_sha256="d" * 64,
        command=("-m", "/models/gemma-test.gguf"),
        runtime_options={"LLAMA_CTX_SIZE": "4096"},
        compose_environment=lambda: dict(compose_environment),
    )


_GEMMA_CONTAINER_ID = "1" * 64
_STARTED_AT = "2026-01-01T00:00:00Z"
_RESTARTED_AT = "2026-01-01T00:00:01Z"
_MISSING_GEMMA_CONTAINER = subprocess.CompletedProcess(
    [], 1, "", "Error: No such container: gemma-local-server",
)


def _container_state(
    *,
    exists: bool = True,
    running: bool = True,
    matches: bool = True,
    started_at: str = _STARTED_AT,
) -> dict:
    return {
        "exists": exists,
        "running": running,
        "matches": matches,
        "container_id": _GEMMA_CONTAINER_ID,
        "started_at": started_at,
        "mismatch_reasons": [] if matches else ["command"],
    }


def _stop_inspection(
    *,
    container_id: str = _GEMMA_CONTAINER_ID,
    running: bool = True,
    started_at: str = _STARTED_AT,
    owned: bool = True,
) -> subprocess.CompletedProcess:
    contract = _runtime_contract("c" * 64)
    inspection = {
        "Id": container_id,
        "Name": "/gemma-local-server",
        "Image": contract.image_id,
        "State": {"Running": running, "StartedAt": started_at},
        "Config": {
            "Image": contract.image_ref,
            "Cmd": contract.command,
            "Labels": {
                "com.docker.compose.service": "gemma-local-server",
                GEMMA_RUNTIME_KIND_LABEL: "gemma",
                GEMMA_RUNTIME_FINGERPRINT_LABEL: contract.fingerprint,
                GEMMA_RUNTIME_VOLUME_LABEL: contract.volume_name,
                GEMMA_RUNTIME_MANIFEST_SHA_LABEL: contract.ready_manifest_sha256,
                GEMMA_RUNTIME_MODEL_SHA_LABEL: contract.model_sha256,
                GEMMA_RUNTIME_PREPARATION_LABEL: str(contract.preparation_version),
            } if owned else {},
        },
        "Mounts": [{
            "Destination": "/models", "Type": "volume",
            "Name": contract.volume_name, "RW": False,
        }],
    }
    return subprocess.CompletedProcess([], 0, json.dumps([inspection]), "")


def _stop_targets(run: mock.Mock) -> list[str]:
    return [call.args[0][-1] for call in run.call_args_list if call.args[0][1] == "stop"]


class LocalGemmaRuntimeManagerTests(unittest.TestCase):
    def test_shutdown_stops_and_preserves_managed_container(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract()
        manager._readiness_cache.add(
            (
                "http://127.0.0.1:18080/v1",
                "gemma-test.gguf",
                "managed",
                "fingerprint-a",
            )
        )

        with mock.patch.object(manager, "_stop_managed_container") as stop:
            manager.shutdown()

        stop.assert_called_once_with()
        self.assertFalse(manager._managed_active)
        self.assertIsNone(manager._active_contract)
        self.assertFalse(manager._readiness_cache)

    def test_shutdown_preserves_state_until_failed_stop_can_be_retried(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract("c" * 64)
        running = _stop_inspection()

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[
                running, running, RuntimeError("stop failed"),
                running, running, subprocess.CompletedProcess([], 0, "", ""),
                _stop_inspection(running=False),
            ],
        ) as run:
            with self.assertRaises(LocalServiceSetupError):
                manager.shutdown()
            self.assertTrue(manager._managed_active)
            self.assertIsNotNone(manager._active_contract)
            report = manager.shutdown()

        self.assertTrue(report["gpu_release_expected"])
        self.assertFalse(manager._managed_active)
        self.assertIsNone(manager._active_contract)
        self.assertFalse(manager._readiness_cache)
        self.assertEqual(_stop_targets(run), [_GEMMA_CONTAINER_ID, _GEMMA_CONTAINER_ID])

    def test_cancelled_startup_can_stop_container_started_by_compose(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()
        cancelled = OperationCancelledError("cancelled during health wait")

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(manager, "_load_runtime_contract", return_value=contract), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 return_value=_container_state(exists=False, running=False, matches=False),
             ), \
             mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(manager, "_assert_managed_container_contract", return_value=_container_state()), \
             mock.patch.object(
                 manager,
                 "_wait_for_any_probe",
                 side_effect=cancelled,
             ), \
             mock.patch.object(manager, "_stop_managed_container") as stop:
            with self.assertRaises(OperationCancelledError):
                manager.ensure_server(settings_page)
            manager.shutdown()

        run_compose.assert_called_once_with(
            "up",
            "-d",
            step_name="up",
            runtime_contract=contract,
        )
        stop.assert_called_once_with()

    def test_cancelled_startup_cleanup_catches_late_container_start(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_start_attempted = True
        manager._active_contract = _runtime_contract("c" * 64)
        cancelled = mock.Mock(return_value=True)
        manager._startup_cancel_checker = cancelled
        stopped = _stop_inspection(running=False, started_at=_RESTARTED_AT)

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[
                _MISSING_GEMMA_CONTAINER,
                _stop_inspection(running=False),
                _stop_inspection(started_at=_RESTARTED_AT),
                _stop_inspection(started_at=_RESTARTED_AT),
                subprocess.CompletedProcess([], 0, "", ""),
                stopped,
            ],
        ) as run, mock.patch(
            "modules.translation.local_runtime.time.monotonic",
            side_effect=[0.0, 0.5, 1.0, 1.1, 4.2],
        ), mock.patch(
            "modules.translation.local_runtime.time.sleep",
        ):
            report = manager.shutdown(cancel_checker=cancelled)

        self.assertTrue(report["gpu_release_expected"])
        self.assertEqual(_stop_targets(run), [_GEMMA_CONTAINER_ID])
        self.assertTrue(all(call.kwargs.get("cancel_checker") is None for call in run.call_args_list))
        cancelled.assert_not_called()

    def test_cancelled_direct_start_only_cleans_up_the_identified_first_start(self) -> None:
        settings_page = _DummyGemmaSettingsPage(api_url="http://127.0.0.1:18080/v1")
        contract = _runtime_contract("c" * 64)
        for late_state in ("running", "replacement", "already_exited"):
            with self.subTest(late_state=late_state):
                manager = LocalGemmaRuntimeManager()
                inspection = _stop_inspection(
                    container_id="2" * 64 if late_state == "replacement" else _GEMMA_CONTAINER_ID,
                    running=late_state != "already_exited",
                    started_at=_RESTARTED_AT,
                )
                responses = [_stop_inspection(running=False), OperationCancelledError(), inspection]
                if late_state == "running":
                    responses.extend((inspection, subprocess.CompletedProcess([], 0),
                                      _stop_inspection(running=False, started_at=_RESTARTED_AT)))
                elif late_state == "already_exited":
                    responses.append(_stop_inspection(started_at="2026-01-01T00:00:02Z"))
                with (
                    mock.patch.object(manager, "validate_server"),
                    mock.patch.object(manager, "_load_runtime_contract", return_value=contract),
                    mock.patch("modules.translation.local_runtime.run_docker_command", side_effect=responses) as run,
                    mock.patch("modules.translation.local_runtime.time.monotonic", side_effect=[0.0, 0.5, 4.0]),
                ):
                    with self.assertRaises(OperationCancelledError):
                        manager.ensure_server(settings_page)
                    if late_state == "running":
                        self.assertTrue(manager.shutdown()["gpu_release_expected"])
                        self.assertEqual(_stop_targets(run), [_GEMMA_CONTAINER_ID])
                    else:
                        with self.assertRaisesRegex(LocalServiceSetupError, "changed during cleanup"):
                            manager.shutdown()
                        if late_state == "already_exited":
                            with self.assertRaisesRegex(LocalServiceSetupError, "changed during cleanup"):
                                manager.shutdown()
                        self.assertEqual(_stop_targets(run), [])

    def test_router_handoff_refuses_running_foreign_container_with_same_name(self) -> None:
        manager = LocalGemmaRuntimeManager()
        running = True

        def docker(command, **_kwargs):
            nonlocal running
            if command[1] == "stop":
                running = False
            if "--format" in command:
                return subprocess.CompletedProcess([], 0, str(running).lower(), "")
            return _stop_inspection(owned=False, running=running)

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command", side_effect=docker,
        ) as run:
            with self.assertRaises(LocalServiceSetupError):
                manager.release_separate_server_for_router()

        self.assertEqual(_stop_targets(run), [])
        self.assertTrue(running)

    def test_router_handoff_uses_only_the_inspected_id_if_name_is_replaced(self) -> None:
        manager = LocalGemmaRuntimeManager()
        running = _stop_inspection()
        replacement = _stop_inspection(container_id="2" * 64)
        stopped = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[running, running, stopped, replacement, replacement],
        ) as run:
            for attempt in range(2):
                with self.subTest(attempt=attempt), self.assertRaises(LocalServiceSetupError):
                    manager.release_separate_server_for_router()

        self.assertEqual(_stop_targets(run), [_GEMMA_CONTAINER_ID])
        self.assertEqual(run.call_args_list[1].args[0][-1], _GEMMA_CONTAINER_ID)

    def test_router_handoff_stops_verified_runtime_and_then_is_a_no_op(self) -> None:
        manager = LocalGemmaRuntimeManager()
        running = _stop_inspection()
        stopped = _stop_inspection(running=False)
        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[
                running, running, subprocess.CompletedProcess([], 0, "", ""),
                stopped, stopped, _MISSING_GEMMA_CONTAINER,
            ],
        ) as run:
            self.assertTrue(manager.release_separate_server_for_router())
            self.assertFalse(manager.release_separate_server_for_router())
            self.assertFalse(manager.release_separate_server_for_router())

        self.assertEqual(_stop_targets(run), [_GEMMA_CONTAINER_ID])

    def test_router_handoff_fails_if_runtime_exits_before_stop(self) -> None:
        manager = LocalGemmaRuntimeManager()
        with (
            mock.patch(
                "modules.translation.local_runtime.run_docker_command",
                side_effect=[_stop_inspection(), _stop_inspection(running=False)],
            ) as run,
            self.assertRaisesRegex(LocalServiceSetupError, "changed during cleanup"),
        ):
            manager.release_separate_server_for_router()
        self.assertEqual(_stop_targets(run), [])

    def test_shutdown_rejects_a_changed_start_and_keeps_ownership_on_retry(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract("c" * 64)
        running = _stop_inspection()
        restarted = _stop_inspection(started_at=_RESTARTED_AT)
        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[running, restarted, restarted],
        ) as run:
            for attempt in range(2):
                with self.subTest(attempt=attempt), self.assertRaises(LocalServiceSetupError):
                    manager.shutdown()
                self.assertTrue(manager._managed_active)
                self.assertIsNotNone(manager._active_contract)

        self.assertEqual(_stop_targets(run), [])

    def test_shutdown_rejects_different_product_contract(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract("d" * 64)
        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=_stop_inspection(),
        ) as run, self.assertRaises(LocalServiceSetupError):
            manager.shutdown()

        self.assertEqual(_stop_targets(run), [])
        self.assertTrue(manager._managed_active)

    def test_stop_inspection_failure_is_not_a_successful_release(self) -> None:
        manager = LocalGemmaRuntimeManager()
        for response in (
            subprocess.CompletedProcess([], 0, "unknown", ""),
            subprocess.CompletedProcess([], 1, "", "daemon unavailable"),
            _stop_inspection(container_id="1" * 12),
        ):
            with self.subTest(response=response.returncode), mock.patch(
                "modules.translation.local_runtime.run_docker_command",
                return_value=response,
            ) as run, self.assertRaises(LocalServiceSetupError):
                manager.release_separate_server_for_router()
            self.assertEqual(_stop_targets(run), [])

    def test_validate_loaded_model_accepts_model_id_basename_match(self) -> None:
        manager = LocalGemmaRuntimeManager()
        payload = {"data": [{"id": "/models/gemma-test.gguf"}]}
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode(
            "utf-8"
        )

        with mock.patch(
            "modules.translation.local_runtime.urlopen",
            return_value=response,
        ):
            manager._validate_loaded_model(
                "http://127.0.0.1:18080/v1",
                "gemma-test.gguf",
            )

    def test_validate_loaded_model_rejects_different_model(self) -> None:
        manager = LocalGemmaRuntimeManager()
        payload = {"data": [{"id": "/models/other.gguf"}]}
        response = mock.MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(payload).encode(
            "utf-8"
        )

        with mock.patch(
            "modules.translation.local_runtime.urlopen",
            return_value=response,
        ), self.assertRaises(LocalServiceResponseError):
            manager._validate_loaded_model(
                "http://127.0.0.1:18080/v1",
                "gemma-test.gguf",
            )

    def test_unmanaged_endpoint_reuses_readiness_cache(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage()
        events: list[dict] = []

        with mock.patch.object(
            manager,
            "_wait_for_any_probe",
            return_value=True,
        ) as wait_for_probe, mock.patch.object(
            manager,
            "_validate_model_with_progress",
        ) as validate_model, mock.patch.object(
            manager,
            "_prewarm_chat_completion_with_progress",
        ) as prewarm:
            manager.ensure_server(settings_page, progress_callback=events.append)
            manager.ensure_server(settings_page, progress_callback=events.append)

        self.assertEqual(wait_for_probe.call_count, 1)
        self.assertEqual(validate_model.call_count, 1)
        self.assertEqual(prewarm.call_count, 1)
        self.assertTrue(any(event.get("readiness_cache_hit") for event in events))

    def test_managed_running_container_reuses_exact_contract_and_cache(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()
        events: list[dict] = []

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(manager, "_load_runtime_contract", return_value=contract), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 return_value=_container_state(),
             ) as inspect_state, \
             mock.patch.object(manager, "_probe_url", return_value=True), \
             mock.patch.object(manager, "_wait_for_any_probe", return_value=True), \
             mock.patch.object(manager, "_validate_model_with_progress"), \
             mock.patch.object(manager, "_prewarm_chat_completion_with_progress"), \
             mock.patch.object(manager, "_log_runtime_metadata"), \
             mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(manager, "_start_managed_container") as start:
            manager.ensure_server(settings_page, progress_callback=events.append)
            manager.ensure_server(settings_page, progress_callback=events.append)

        self.assertEqual(inspect_state.call_count, 2)
        run_compose.assert_not_called()
        start.assert_not_called()
        self.assertTrue(any(event.get("readiness_cache_hit") for event in events))

    def test_first_cleanup_uses_the_lifetime_accepted_by_ensure_server(self) -> None:
        settings_page = _DummyGemmaSettingsPage(api_url="http://127.0.0.1:18080/v1")
        contract = _runtime_contract("c" * 64)
        replacements = ({"container_id": "2" * 64}, {"started_at": _RESTARTED_AT})
        for startup in ("reuse", "cache", "start", "compose", "standby"):
            for replacement in replacements if startup == "standby" else ({}, *replacements):
                with self.subTest(startup=startup, replacement=replacement):
                    manager = LocalGemmaRuntimeManager()
                    inspection = {
                        "start": _stop_inspection(running=False, started_at="2025-12-31T23:59:59Z"),
                        "compose": _MISSING_GEMMA_CONTAINER,
                    }.get(startup, _stop_inspection())

                    def compose(*_args, **_kwargs):
                        nonlocal inspection
                        inspection = _stop_inspection()

                    def docker(command, **_kwargs):
                        nonlocal inspection
                        if command[1] == "start":
                            inspection = _stop_inspection()
                        elif command[1] == "stop":
                            inspection = _stop_inspection(running=False, **replacement)
                        return inspection

                    with (
                        mock.patch.object(manager, "validate_server"),
                        mock.patch.object(manager, "_load_runtime_contract", return_value=contract),
                        mock.patch.object(manager, "_probe_url", return_value=True),
                        mock.patch.object(manager, "_wait_for_any_probe", return_value=True) as wait,
                        mock.patch.object(manager, "_validate_model_with_progress"),
                        mock.patch.object(manager, "_prewarm_chat_completion_with_progress"),
                        mock.patch.object(manager, "_log_runtime_metadata"),
                        mock.patch.object(manager, "_run_compose", side_effect=compose),
                        mock.patch("modules.translation.local_runtime.run_docker_command", side_effect=docker) as run,
                    ):
                        manager.ensure_server(settings_page)
                        if startup == "start":
                            self.assertIn(
                                ["docker", "start", _GEMMA_CONTAINER_ID],
                                [call.args[0] for call in run.call_args_list],
                            )
                        if startup == "cache":
                            manager.ensure_server(settings_page)
                            wait.assert_called_once()
                        if startup == "standby":
                            inspection = _stop_inspection(running=False)
                            self.assertFalse(manager.release_separate_server_for_router())
                        inspection = _stop_inspection(**replacement)
                        cleanup = (
                            manager.release_separate_server_for_router if startup == "cache" else manager.shutdown
                        )
                        if replacement:
                            with self.assertRaisesRegex(LocalServiceSetupError, "changed during cleanup"):
                                cleanup()
                            self.assertEqual(_stop_targets(run), [])
                        else:
                            result = cleanup()
                            self.assertTrue(result if startup == "cache" else result["gpu_release_expected"])
                            self.assertEqual(_stop_targets(run), [_GEMMA_CONTAINER_ID])

    def test_exact_stopped_container_uses_direct_docker_start(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(manager, "_load_runtime_contract", return_value=contract), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 side_effect=[_container_state(running=False), _container_state(started_at=_RESTARTED_AT)],
             ), \
             mock.patch.object(manager, "_start_managed_container") as start, \
             mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(manager, "_wait_for_any_probe", return_value=True), \
             mock.patch.object(manager, "_validate_model_with_progress"), \
             mock.patch.object(manager, "_prewarm_chat_completion_with_progress"), \
             mock.patch.object(manager, "_log_runtime_metadata"):
            manager.ensure_server(settings_page)

        start.assert_called_once_with(_GEMMA_CONTAINER_ID)
        run_compose.assert_not_called()

    def test_fingerprint_mismatch_force_recreates_container(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()
        events: list[dict] = []

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(manager, "_load_runtime_contract", return_value=contract), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 return_value=_container_state(matches=False),
             ), \
             mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(manager, "_assert_managed_container_contract", return_value=_container_state()), \
             mock.patch.object(manager, "_wait_for_any_probe", return_value=True), \
             mock.patch.object(manager, "_validate_model_with_progress"), \
             mock.patch.object(manager, "_prewarm_chat_completion_with_progress"), \
             mock.patch.object(manager, "_log_runtime_metadata"):
            manager.ensure_server(settings_page, progress_callback=events.append)

        run_compose.assert_called_once_with(
            "up",
            "-d",
            "--force-recreate",
            step_name="recreate",
            runtime_contract=contract,
        )
        self.assertTrue(
            any(event.get("step_key") == "compose_recreate" for event in events)
        )

    def test_cache_rechecks_container_and_restarts_if_stopped_externally(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(manager, "_load_runtime_contract", return_value=contract), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 side_effect=[
                     _container_state(),
                     _container_state(running=False),
                     _container_state(running=False),
                     _container_state(started_at=_RESTARTED_AT),
                 ],
             ), \
             mock.patch.object(manager, "_probe_url", return_value=False), \
             mock.patch.object(manager, "_start_managed_container") as start, \
             mock.patch.object(manager, "_wait_for_any_probe", return_value=True) as wait, \
             mock.patch.object(manager, "_validate_model_with_progress"), \
             mock.patch.object(manager, "_prewarm_chat_completion_with_progress"), \
             mock.patch.object(manager, "_log_runtime_metadata"):
            manager.ensure_server(settings_page)
            manager.ensure_server(settings_page)

        start.assert_called_once_with(_GEMMA_CONTAINER_ID)
        self.assertEqual(wait.call_count, 2)

    def test_connection_failure_does_not_seed_readiness_cache(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage()

        with mock.patch.object(
            manager,
            "_wait_for_any_probe",
            side_effect=[False, True],
        ) as wait_for_probe, mock.patch.object(
            manager,
            "_validate_model_with_progress",
        ), mock.patch.object(
            manager,
            "_prewarm_chat_completion_with_progress",
        ):
            with self.assertRaises(LocalServiceConnectionError):
                manager.ensure_server(settings_page)
            manager.ensure_server(settings_page)

        self.assertEqual(wait_for_probe.call_count, 2)

    def test_managed_health_timeout_can_retry_without_cached_readiness(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(
                 manager,
                 "_load_runtime_contract",
                 return_value=contract,
             ), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 return_value=_container_state(),
             ), \
             mock.patch.object(
                 manager,
                 "_wait_for_any_probe",
                 side_effect=[False, True],
             ) as wait_for_probe, \
             mock.patch.object(manager, "_validate_model_with_progress"), \
             mock.patch.object(
                 manager,
                 "_prewarm_chat_completion_with_progress",
             ), \
             mock.patch.object(manager, "_log_runtime_metadata"):
            with self.assertRaisesRegex(
                LocalServiceSetupError,
                "Timed out while waiting for Gemma",
            ):
                manager.ensure_server(settings_page)
            self.assertFalse(manager._readiness_cache)

            manager.ensure_server(settings_page)

        self.assertEqual(wait_for_probe.call_count, 2)
        self.assertEqual(len(manager._readiness_cache), 1)

    def test_initial_cancellation_avoids_docker_runtime_probe(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )

        with mock.patch.object(manager, "_load_runtime_contract") as load_contract:
            with self.assertRaises(OperationCancelledError):
                manager.ensure_server(
                    settings_page,
                    cancel_checker=lambda: True,
                )

        load_contract.assert_not_called()

    def test_managed_runtime_prewarms_after_model_validation(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()
        events: list[dict] = []

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(manager, "_load_runtime_contract", return_value=contract), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 return_value=_container_state(),
             ), \
             mock.patch.object(manager, "_wait_for_any_probe", return_value=True), \
             mock.patch.object(manager, "_validate_model_with_progress"), \
             mock.patch.object(manager, "_prewarm_chat_completion") as prewarm, \
             mock.patch.object(manager, "_log_runtime_metadata"):
            manager.ensure_server(
                settings_page,
                progress_callback=events.append,
            )

        prewarm.assert_called_once()
        self.assertTrue(
            any(event.get("step_key") == "chat_prewarm" for event in events)
        )

    def test_chat_prewarm_cancellation_returns_without_waiting_for_blocked_io(self) -> None:
        manager = LocalGemmaRuntimeManager()
        request_started = threading.Event()
        release_request = threading.Event()

        def blocked_urlopen(*_args, **_kwargs):
            request_started.set()
            release_request.wait(timeout=5.0)
            return mock.MagicMock()

        started_at = time.monotonic()
        try:
            with mock.patch(
                "modules.translation.local_runtime.urlopen",
                side_effect=blocked_urlopen,
            ), self.assertRaises(OperationCancelledError):
                manager._prewarm_chat_completion(
                    "http://127.0.0.1:18080/v1",
                    "gemma-test.gguf",
                    cancel_checker=request_started.is_set,
                )
        finally:
            release_request.set()

        self.assertLess(time.monotonic() - started_at, 1.0)

    def test_build_env_uses_exact_runtime_contract(self) -> None:
        manager = LocalGemmaRuntimeManager()
        contract = _runtime_contract()
        env = manager._build_env(runtime_contract=contract)

        self.assertEqual(env["LLAMA_CPP_IMAGE"], DEFAULT_GEMMA_LLAMA_CPP_IMAGE)
        self.assertEqual(env["LLAMA_CPP_PULL_POLICY"], "missing")
        self.assertEqual(env["GEMMA_MODEL_VOLUME"], DEFAULT_GEMMA_MODEL_VOLUME)
        self.assertEqual(env["GEMMA_RUNTIME_FINGERPRINT"], "fingerprint-a")

    def test_translation_cache_identity_resolves_without_starting_container(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1",
        )
        contract = _runtime_contract()

        with mock.patch.object(
            manager,
            "_load_runtime_contract",
            return_value=contract,
        ) as load_contract, mock.patch.object(
            manager,
            "_ensure_server_uncached",
        ) as ensure_uncached:
            identity = manager.get_translation_cache_identity(settings)

        load_contract.assert_called_once_with("gemma-test.gguf")
        ensure_uncached.assert_not_called()
        self.assertEqual(identity["model_sha256"], "b" * 64)
        self.assertEqual(identity["runtime_fingerprint"], "fingerprint-a")
        self.assertEqual(identity["runtime_command_sha256"], "c" * 64)
        self.assertEqual(identity["runtime_options"], {"LLAMA_CTX_SIZE": "4096"})

    def test_managed_runtime_instance_identity_uses_active_container_start(self) -> None:
        manager = LocalGemmaRuntimeManager()
        contract = _runtime_contract()
        manager._managed_active = True
        manager._active_contract = contract
        settings = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1",
        )
        state = {
            "exists": True,
            "running": True,
            "matches": True,
            "container_id": "container-a",
            "started_at": "2026-11-28T10:00:00Z",
        }

        with mock.patch.object(
            manager,
            "_inspect_managed_container_state",
            return_value=state,
        ) as inspect:
            identity = manager.get_managed_runtime_instance_identity(settings)

        inspect.assert_called_once_with(contract)
        self.assertEqual(identity, ("container-a", "2026-11-28T10:00:00Z"))

    def test_managed_runtime_instance_identity_rejects_external_stop(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract()
        settings = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1",
        )

        with mock.patch.object(
            manager,
            "_inspect_managed_container_state",
            return_value=_container_state(running=False),
        ):
            with self.assertRaisesRegex(
                LocalServiceSetupError,
                "stopped or changed outside the application",
            ):
                manager.get_managed_runtime_instance_identity(settings)

        with mock.patch.object(manager, "_stop_managed_container") as stop:
            manager.shutdown()
        stop.assert_called_once_with()

    def test_standalone_managed_inference_lease_releases_after_cancellation(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract()
        settings = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1",
        )

        with (
            mock.patch.object(
                manager,
                "_load_runtime_contract",
                return_value=manager._active_contract,
            ),
            mock.patch.object(manager, "_stop_managed_container") as stop,
        ):
            with self.assertRaises(OperationCancelledError):
                with manager.router_inference_lease(
                    settings,
                    expected_api_base_url="http://127.0.0.1:18080/v1",
                    expected_model="gemma-test.gguf",
                ):
                    raise OperationCancelledError("cancelled")
            manager.shutdown()

        stop.assert_called_once_with()

    def test_standalone_managed_inference_leases_allow_parallel_requests(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract()
        settings = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1",
        )
        second_entered = threading.Event()
        release_second = threading.Event()

        def second_request() -> None:
            with manager.router_inference_lease(settings):
                second_entered.set()
                release_second.wait(1.0)

        with mock.patch.object(
            manager,
            "_load_runtime_contract",
            return_value=manager._active_contract,
        ):
            with manager.router_inference_lease(settings):
                thread = threading.Thread(target=second_request)
                thread.start()
                self.assertTrue(second_entered.wait(1.0))
                release_second.set()
                thread.join(timeout=1.0)

        self.assertFalse(thread.is_alive())

    def test_router_request_lease_yields_matching_identity_without_manager_lock(self) -> None:
        manager = LocalGemmaRuntimeManager()
        pair = router_pair_for_engine_key("PaddleOCR VL")
        self.assertIsNotNone(pair)
        manager._router_spec = SimpleNamespace(pair=pair)
        manager._router_pair = pair
        lease_active = False

        @contextmanager
        def router_lease(*, pair, model_alias):
            nonlocal lease_active
            self.assertEqual(pair, manager._router_spec.pair)
            self.assertEqual(model_alias, DEFAULT_GEMMA_ROUTER_MODEL)
            lease_active = True
            try:
                yield
            finally:
                lease_active = False

        manager._router_coordinator = SimpleNamespace(
            current_pair_for_gemma=mock.Mock(return_value=pair),
            snapshot=mock.Mock(
                return_value=SimpleNamespace(
                    fingerprint="router-fingerprint",
                    model_generation=3,
                )
            ),
            inference_lease=mock.Mock(side_effect=router_lease),
        )
        settings = _DummyGemmaSettingsPage(
            api_url=pair.gemma_endpoint,
            model=DEFAULT_GEMMA_ROUTER_MODEL,
        )
        self.assertIsNone(manager.get_managed_runtime_instance_identity(settings))
        acquired = threading.Event()

        def acquire_manager_lock() -> None:
            with manager._lock:
                acquired.set()

        with manager.router_inference_lease(
            settings,
            expected_api_base_url=pair.gemma_endpoint,
            expected_model=DEFAULT_GEMMA_ROUTER_MODEL,
        ) as identity:
            self.assertTrue(lease_active)
            self.assertTrue(identity["managed"])
            self.assertEqual(identity["router_fingerprint"], "router-fingerprint")
            thread = threading.Thread(target=acquire_manager_lock)
            thread.start()
            self.assertTrue(acquired.wait(1.0))
            thread.join(timeout=1.0)

        with self.assertRaisesRegex(
            LocalServiceSetupError,
            "route changed before request dispatch",
        ):
            with manager.router_inference_lease(
                settings,
                expected_api_base_url=pair.gemma_endpoint,
                expected_model="wrong-model.gguf",
            ):
                self.fail("mismatched managed route must not yield")

    def test_router_managed_inference_uses_manager_lifecycle_reader(self) -> None:
        manager = LocalGemmaRuntimeManager()
        pair = router_pair_for_engine_key("PaddleOCR VL")
        self.assertIsNotNone(pair)
        manager._router_spec = SimpleNamespace(pair=pair)
        manager._router_pair = pair
        settings = _DummyGemmaSettingsPage(
            api_url=pair.gemma_endpoint,
            model=DEFAULT_GEMMA_ROUTER_MODEL,
        )

        @contextmanager
        def router_lease(*, pair, model_alias):
            self.assertEqual(manager._managed_inference_count, 1)
            yield

        manager._router_coordinator = SimpleNamespace(
            current_pair_for_gemma=mock.Mock(return_value=pair),
            snapshot=mock.Mock(
                return_value=SimpleNamespace(
                    fingerprint="router-fingerprint",
                    model_generation=3,
                )
            ),
            inference_lease=mock.Mock(side_effect=router_lease),
        )

        with manager.router_inference_lease(settings) as identity:
            self.assertTrue(identity["router"])
            self.assertEqual(manager._managed_inference_count, 1)

        self.assertEqual(manager._managed_inference_count, 0)

    def test_standalone_managed_inference_lease_blocks_shutdown(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manager._managed_active = True
        manager._active_contract = _runtime_contract()
        settings = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1",
        )
        shutdown_started = threading.Event()
        container_stop_entered = threading.Event()
        shutdown_finished = threading.Event()

        def shutdown() -> None:
            shutdown_started.set()
            manager.shutdown()
            shutdown_finished.set()

        with (
            mock.patch.object(
                manager,
                "_load_runtime_contract",
                return_value=manager._active_contract,
            ),
            mock.patch.object(
                manager,
                "_stop_managed_container",
                side_effect=container_stop_entered.set,
            ),
        ):
            with manager.router_inference_lease(
                settings,
                expected_api_base_url="http://127.0.0.1:18080/v1",
                expected_model="gemma-test.gguf",
            ) as identity:
                self.assertTrue(identity["managed"])
                thread = threading.Thread(target=shutdown)
                thread.start()
                self.assertTrue(shutdown_started.wait(1.0))
                self.assertFalse(container_stop_entered.wait(0.05))
                self.assertTrue(manager._managed_active)

            thread.join(timeout=1.0)

        self.assertFalse(thread.is_alive())
        self.assertTrue(container_stop_entered.is_set())
        self.assertTrue(shutdown_finished.is_set())
        self.assertFalse(manager._managed_active)

    def test_unmanaged_endpoint_has_no_unverifiable_result_cache_identity(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings = _DummyGemmaSettingsPage()

        with mock.patch.object(manager, "_load_runtime_contract") as load_contract:
            identity = manager.get_translation_cache_identity(settings)
            instance_identity = manager.get_managed_runtime_instance_identity(settings)

        self.assertIsNone(identity)
        self.assertIsNone(instance_identity)
        load_contract.assert_not_called()

    def test_load_contract_rejects_model_paths_before_docker_probe(self) -> None:
        manager = LocalGemmaRuntimeManager()

        with mock.patch.object(manager, "_ensure_runtime_image_id") as ensure_image:
            with self.assertRaisesRegex(
                LocalServiceSetupError,
                "Invalid Gemma model filename",
            ):
                manager._load_runtime_contract("../gemma-test.gguf")

        ensure_image.assert_not_called()

    def test_runtime_contract_volume_probe_is_cached_for_the_same_setup_seal(self) -> None:
        manager = LocalGemmaRuntimeManager()
        contract = _runtime_contract()
        state = {
            "llama_image": {
                "ref": DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
                "id": contract.image_id,
            }
        }

        with mock.patch(
            "modules.translation.local_runtime.active_windows_install_state",
            return_value=state,
        ), mock.patch.object(
            manager,
            "_probe_model_volume",
            return_value=(b"{}", "a" * 64, 123),
        ) as probe, mock.patch(
            "modules.translation.local_runtime.build_gemma_runtime_contract",
            return_value=contract,
        ) as build, mock.patch.object(
            manager,
            "_ensure_runtime_image_id",
            side_effect=AssertionError("sealed image ID should be reused"),
        ):
            first = manager._load_runtime_contract("gemma-test.gguf")
            second = manager._load_runtime_contract("gemma-test.gguf")

        self.assertIs(first, contract)
        self.assertIs(second, contract)
        probe.assert_called_once()
        build.assert_called_once()

    def test_runtime_contract_cache_invalidates_when_sealed_image_identity_changes(self) -> None:
        manager = LocalGemmaRuntimeManager()
        first_contract = _runtime_contract("fingerprint-a")
        second_contract = _runtime_contract("fingerprint-b")
        states = [
            {
                "llama_image": {
                    "ref": DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
                    "id": "sha256:first",
                }
            },
            {
                "llama_image": {
                    "ref": DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
                    "id": "sha256:second",
                }
            },
        ]

        with mock.patch(
            "modules.translation.local_runtime.active_windows_install_state",
            side_effect=states,
        ), mock.patch.object(
            manager,
            "_probe_model_volume",
            return_value=(b"{}", "a" * 64, 123),
        ) as probe, mock.patch(
            "modules.translation.local_runtime.build_gemma_runtime_contract",
            side_effect=[first_contract, second_contract],
        ):
            first = manager._load_runtime_contract("gemma-test.gguf")
            second = manager._load_runtime_contract("gemma-test.gguf")

        self.assertIs(first, first_contract)
        self.assertIs(second, second_contract)
        self.assertEqual(probe.call_count, 2)

    def test_runtime_image_probe_never_pulls_when_missing(self) -> None:
        manager = LocalGemmaRuntimeManager()
        present = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="sha256:present\n",
            stderr="",
        )
        missing = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="missing",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=present,
        ) as run:
            self.assertEqual(
                manager._ensure_runtime_image_id(DEFAULT_GEMMA_LLAMA_CPP_IMAGE),
                "sha256:present",
            )
        self.assertEqual(run.call_count, 1)

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=missing,
        ) as run, self.assertRaisesRegex(
            LocalServiceSetupError,
            "setup-sealed Gemma runtime image is missing",
        ):
            manager._ensure_runtime_image_id(DEFAULT_GEMMA_LLAMA_CPP_IMAGE)
        self.assertEqual(run.call_count, 1)
        self.assertNotIn("pull", run.call_args.args[0])

    def test_runtime_image_missing_is_reported_as_setup_error(self) -> None:
        manager = LocalGemmaRuntimeManager()
        missing = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="missing",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=missing,
        ), self.assertRaisesRegex(
            LocalServiceSetupError,
            "setup-sealed Gemma runtime image is missing",
        ):
            manager._ensure_runtime_image_id(DEFAULT_GEMMA_LLAMA_CPP_IMAGE)

    def test_runtime_image_empty_id_is_rejected_without_pull(self) -> None:
        manager = LocalGemmaRuntimeManager()
        empty_inspect = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="",
            stderr="",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=empty_inspect,
        ), self.assertRaisesRegex(
            LocalServiceSetupError,
            "setup-sealed Gemma runtime image is missing",
        ):
            manager._ensure_runtime_image_id(DEFAULT_GEMMA_LLAMA_CPP_IMAGE)

    def test_volume_probe_reads_only_manifest_hash_and_model_size(self) -> None:
        manager = LocalGemmaRuntimeManager()
        manifest = b'{"ready":true}'
        stdout = (
            "manifest_sha256=" + ("a" * 64) + "\n"
            "manifest_base64="
            + base64.b64encode(manifest).decode("ascii")
            + "\nmodel_bytes=14585439872\n"
        )
        volume_inspection = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                '{"comic-translate.runtime":"Gemma",'
                '"comic-translate.preparation-version":"'
                f'{GEMMA_RUNTIME_PREPARATION_VERSION}"}}'
            ),
            stderr="",
        )
        probe = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=stdout,
            stderr="",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[volume_inspection, probe],
        ) as run, mock.patch(
            "modules.utils.llama_cpp_runtime.remove_named_container",
        ) as remove:
            result = manager._probe_model_volume(
                volume_name=DEFAULT_GEMMA_MODEL_VOLUME,
                model_name="gemma-test.gguf",
                image_ref=DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
            )

        remove.assert_called_once_with("comic-translate-gemma-volume-probe")
        self.assertEqual(result, (manifest, "a" * 64, 14_585_439_872))
        command_text = " ".join(run.call_args_list[1].args[0])
        self.assertIn("sha256sum \"$manifest_path\"", command_text)
        self.assertNotIn("sha256sum \"$model_path\"", command_text)

    def test_missing_volume_is_rejected_without_docker_run(self) -> None:
        manager = LocalGemmaRuntimeManager()
        missing = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="No such volume",
        )

        # 없는 볼륨은 준비 스크립트로 해결되는 상태다. 계약을 읽는 쪽이 자동
        # 프로비저닝과 최종 오류를 구분할 수 있도록 전용 표식으로 올린다.
        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=missing,
        ) as run, self.assertRaisesRegex(
            _GemmaVolumeNotProvisioned,
            "does not exist",
        ):
            manager._probe_model_volume(
                volume_name=DEFAULT_GEMMA_MODEL_VOLUME,
                model_name="gemma-test.gguf",
                image_ref=DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
            )

        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0][1:3], ["volume", "inspect"])

    def test_volume_probe_rejects_malformed_labels(self) -> None:
        manager = LocalGemmaRuntimeManager()
        malformed = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="{not-json",
            stderr="",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=malformed,
        ) as run, self.assertRaisesRegex(
            LocalServiceSetupError,
            "Unable to parse Docker labels",
        ):
            manager._probe_model_volume(
                volume_name=DEFAULT_GEMMA_MODEL_VOLUME,
                model_name="gemma-test.gguf",
                image_ref=DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
            )

        self.assertEqual(run.call_count, 1)

    def test_volume_probe_rejects_wrong_labels(self) -> None:
        manager = LocalGemmaRuntimeManager()
        wrong_labels = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout='{"comic-translate.runtime":"Other"}',
            stderr="",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            return_value=wrong_labels,
        ) as run, self.assertRaisesRegex(
            LocalServiceSetupError,
            "volume labels do not match",
        ):
            manager._probe_model_volume(
                volume_name=DEFAULT_GEMMA_MODEL_VOLUME,
                model_name="gemma-test.gguf",
                image_ref=DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
            )

        self.assertEqual(run.call_count, 1)

    def test_volume_probe_rejects_malformed_probe_output(self) -> None:
        manager = LocalGemmaRuntimeManager()
        volume_inspection = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=(
                '{"comic-translate.runtime":"Gemma",'
                '"comic-translate.preparation-version":"'
                f'{GEMMA_RUNTIME_PREPARATION_VERSION}"}}'
            ),
            stderr="",
        )
        malformed_probe = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="manifest_sha256=not-enough-fields\n",
            stderr="",
        )

        with mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=[volume_inspection, malformed_probe],
        ), mock.patch(
            "modules.utils.llama_cpp_runtime.remove_named_container",
        ) as remove, self.assertRaisesRegex(
            LocalServiceSetupError,
            "Unable to parse the prepared Gemma volume probe output",
        ):
            manager._probe_model_volume(
                volume_name=DEFAULT_GEMMA_MODEL_VOLUME,
                model_name="gemma-test.gguf",
                image_ref=DEFAULT_GEMMA_LLAMA_CPP_IMAGE,
            )

        remove.assert_called_once_with("comic-translate-gemma-volume-probe")

    def test_compose_failure_is_reported_with_requested_image(self) -> None:
        manager = LocalGemmaRuntimeManager()
        contract = _runtime_contract()

        with mock.patch.object(
            manager,
            "_resolve_compose_command",
            return_value=["docker", "compose"],
        ), mock.patch(
            "modules.translation.local_runtime.run_docker_command",
            side_effect=RuntimeError("compose failed"),
        ), self.assertRaisesRegex(
            LocalServiceSetupError,
            "Requested image:",
        ):
            manager._run_compose(
                "up",
                "-d",
                step_name="up",
                runtime_contract=contract,
            )

    def test_post_create_contract_mismatch_fails_startup(self) -> None:
        manager = LocalGemmaRuntimeManager()
        settings_page = _DummyGemmaSettingsPage(
            api_url="http://127.0.0.1:18080/v1"
        )
        contract = _runtime_contract()
        mismatch = LocalServiceSetupError(
            "post-create mismatch",
            service_name="Gemma",
            settings_page_name="Gemma Local Server Settings",
        )

        with mock.patch.object(manager, "validate_server"), \
             mock.patch.object(
                 manager,
                 "_load_runtime_contract",
                 return_value=contract,
             ), \
             mock.patch.object(
                 manager,
                 "_inspect_managed_container_state",
                 return_value=_container_state(
                     exists=False,
                     running=False,
                     matches=False,
                 ),
             ), \
             mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(
                 manager,
                 "_assert_managed_container_contract",
                 side_effect=mismatch,
             ):
            with self.assertRaisesRegex(
                LocalServiceSetupError,
                "post-create mismatch",
            ):
                manager.ensure_server(settings_page)

        run_compose.assert_called_once()
        self.assertFalse(manager._readiness_cache)


if __name__ == "__main__":
    unittest.main()
