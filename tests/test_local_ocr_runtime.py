from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import unittest
from unittest import mock
from urllib.error import HTTPError

from modules.ocr.local_runtime import (
    HUNYUAN_OCR_LLAMA_CPP_IMAGE_REF,
    MANGALMM_LLAMA_CPP_IMAGE_REF,
    PADDLEOCR_LLAMA_CPP_IMAGE_DIGEST,
    PADDLEOCR_LLAMA_CPP_IMAGE_REF,
    PADDLEOCR_SPOTTING_LLAMA_CPP_IMAGE_DIGEST,
    PADDLEOCR_SPOTTING_LLAMA_CPP_IMAGE_REF,
    LocalOCRRuntimeManager,
)
from modules.ocr.hunyuan_llamacpp_runtime_contract import (
    DEFAULT_HUNYUAN_OCR_MODEL_VOLUME,
    DEFAULT_HUNYUAN_OCR_READY_MANIFEST,
    HUNYUAN_OCR_MODEL_ALIAS,
    HUNYUAN_OCR_MODEL_SPECS,
    HUNYUAN_OCR_RUNTIME_MANIFEST_SCHEMA_VERSION,
    HUNYUAN_OCR_RUNTIME_PREPARATION_VERSION,
    HunyuanOCRRuntimeContract,
    build_hunyuan_ocr_runtime_contract,
)
from modules.ocr.mangalmm_llamacpp_runtime_contract import (
    DEFAULT_MANGALMM_MODEL_VOLUME,
    DEFAULT_MANGALMM_READY_MANIFEST,
    MangaLMMRuntimeContract,
)
from modules.ocr.paddle_llamacpp_runtime_contract import (
    DEFAULT_PADDLE_LLAMA_MODEL_VOLUME,
    DEFAULT_PADDLE_LLAMA_READY_MANIFEST,
    PADDLE_LLAMA_MMPROJ_NAME,
    PADDLE_LLAMA_MODEL_NAME,
    PADDLE_LLAMA_MODEL_SPECS,
    PaddleLlamaRuntimeContract,
)
from modules.ocr.paddleocr_vl_spotting.runtime_contract import (
    DEFAULT_PADDLE_SPOTTING_MODEL_VOLUME,
    DEFAULT_PADDLE_SPOTTING_READY_MANIFEST,
    PADDLE_SPOTTING_IMAGE_MAX_PIXELS,
    PADDLE_SPOTTING_MMPROJ_NAME,
    PADDLE_SPOTTING_MODEL_NAME,
    PADDLE_SPOTTING_MODEL_SPECS,
    PaddleSpottingRuntimeContract,
)
from modules.utils.exceptions import LocalServiceSetupError, OperationCancelledError
from modules.utils.llama_cpp_runtime import DEFAULT_LLAMA_CPP_IMAGE


class _DummySettingsPage:
    def __init__(
        self,
        *,
        paddle_url: str = (
            "http://127.0.0.1:18000/v1/chat/completions"
        ),
        hunyuan_url: str = "http://127.0.0.1:28080/v1",
        mangalmm_url: str = "http://127.0.0.1:28081/v1",
        spotting_url: str = (
            "http://127.0.0.1:18002/v1/chat/completions"
        ),
    ) -> None:
        self._paddle_url = paddle_url
        self._hunyuan_url = hunyuan_url
        self._mangalmm_url = mangalmm_url
        self._spotting_url = spotting_url

    def get_paddleocr_vl_settings(self) -> dict:
        return {"server_url": self._paddle_url}

    def get_hunyuan_ocr_settings(self) -> dict:
        return {"server_url": self._hunyuan_url}

    def get_mangalmm_ocr_settings(self) -> dict:
        return {"server_url": self._mangalmm_url}

    def get_paddleocr_vl_spotting_settings(self) -> dict:
        return {"server_url": self._spotting_url}


def _paddle_contract() -> PaddleLlamaRuntimeContract:
    return PaddleLlamaRuntimeContract(
        volume_name=DEFAULT_PADDLE_LLAMA_MODEL_VOLUME,
        ready_manifest_name=DEFAULT_PADDLE_LLAMA_READY_MANIFEST,
        ready_manifest_sha256="a" * 64,
        preparation_version=1,
        llama_image_ref=PADDLEOCR_LLAMA_CPP_IMAGE_REF,
        llama_image_id="sha256:llama-image-id",
        compose_file_sha256="compose",
        command_sha256="command",
        fingerprint="runtime",
        command=("--example",),
        runtime_options={"PADDLEOCR_LLAMA_SLEEP_IDLE_SECONDS": "5"},
    )


def _mangalmm_contract() -> MangaLMMRuntimeContract:
    return MangaLMMRuntimeContract(
        volume_name=DEFAULT_MANGALMM_MODEL_VOLUME,
        ready_manifest_name=DEFAULT_MANGALMM_READY_MANIFEST,
        ready_manifest_sha256="b" * 64,
        preparation_version=2,
        llama_image_ref=MANGALMM_LLAMA_CPP_IMAGE_REF,
        llama_image_id="sha256:mangalmm-image-id",
        compose_file_sha256="mangalmm-compose",
        command_sha256="mangalmm-command",
        fingerprint="mangalmm-runtime",
        command=("--example",),
        runtime_options={},
    )


def _paddle_spotting_contract() -> PaddleSpottingRuntimeContract:
    return PaddleSpottingRuntimeContract(
        volume_name=DEFAULT_PADDLE_SPOTTING_MODEL_VOLUME,
        ready_manifest_name=DEFAULT_PADDLE_SPOTTING_READY_MANIFEST,
        ready_manifest_sha256="c" * 64,
        preparation_version=2,
        llama_image_ref=PADDLEOCR_SPOTTING_LLAMA_CPP_IMAGE_REF,
        llama_image_id="sha256:spotting-image-id",
        compose_file_sha256="spotting-compose",
        command_sha256="spotting-command",
        fingerprint="spotting-runtime",
        command=("--special",),
        runtime_options={},
    )


def _hunyuan_contract() -> HunyuanOCRRuntimeContract:
    return HunyuanOCRRuntimeContract(
        volume_name=DEFAULT_HUNYUAN_OCR_MODEL_VOLUME,
        ready_manifest_name=DEFAULT_HUNYUAN_OCR_READY_MANIFEST,
        ready_manifest_sha256="d" * 64,
        preparation_version=1,
        llama_image_ref=HUNYUAN_OCR_LLAMA_CPP_IMAGE_REF,
        llama_image_id="sha256:hunyuan-image-id",
        compose_file_sha256="compose",
        command_sha256="command",
        fingerprint="hunyuan-runtime",
        command=("--example",),
        runtime_options={},
    )


_MANAGED_OCR_CASES = (
    ("PaddleOCR VL", "paddleocr-llamacpp", 18000, "paddleocr", "_paddle_runtime_contract", _paddle_contract),
    ("PaddleOCR VL Spotting", "paddleocr-spotting-llamacpp", 18002, "paddleocr-spotting", "_paddle_spotting_runtime_contract", _paddle_spotting_contract),
    ("MangaLMM", "mangalmm-local-server", 28081, "mangalmm", "_mangalmm_runtime_contract", _mangalmm_contract),
    ("HunyuanOCR", "hunyuanocr-local-server", 28080, "hunyuanocr", "_hunyuan_ocr_runtime_contract", _hunyuan_contract),
)


def _docker_inspection(
    case, *, status="running", fingerprint=None, wsl="", writable=False,
    published=True, owned=True, image_id=None,
):
    _, name, port, label, _, make_contract = case
    contract = make_contract()
    inspection = {
        "Name": f"/{name}",
        "State": {"Running": status == "running", "Status": status},
        "Image": image_id or contract.llama_image_id,
        "Config": {
            "Labels": {
                "com.docker.compose.service": name if owned else "other",
                f"com.comictranslate.{label}-runtime-fingerprint": fingerprint or contract.fingerprint,
                "desktop.docker.io/wsl-distro": wsl,
            },
        },
        "Mounts": [{"Type": "volume", "Name": contract.volume_name, "Destination": "/models", "RW": writable}],
        "NetworkSettings": {"Ports": {
            "8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(port)}]
            if status == "running" and published else None,
        }},
    }
    return subprocess.CompletedProcess([], 0, json.dumps([inspection]), "")


class LocalOCRRuntimeManagerTests(unittest.TestCase):
    def test_unowned_listener_never_supplies_managed_readiness(self) -> None:
        for case in _MANAGED_OCR_CASES:
            engine, name, _, _, contract_method, make_contract = case
            for cached in (False, True):
                for observed_health in ("healthy", "loading"):
                    for failure in ("missing", "inspect-error", "invalid-inspect", "stopped", "foreign", "unpublished"):
                        with self.subTest(engine=engine, cached=cached, health=observed_health, failure=failure):
                            manager = LocalOCRRuntimeManager()
                            settings = _DummySettingsPage()
                            if cached:
                                manager._readiness_cache.add(manager._readiness_cache_key(engine, settings, managed=True))
                                if failure in ("missing", "foreign"):
                                    manager._active_engine = manager._managed_start_attempted_engine = engine
                            if failure in ("missing", "inspect-error"):
                                stderr = f"Error: No such container: {name}" if failure == "missing" else "Docker daemon refused the inspection"
                                inspection = subprocess.CompletedProcess([], 1, "[]", stderr)
                            elif failure == "invalid-inspect":
                                inspection = subprocess.CompletedProcess([], 0, "[{}]", "")
                            else:
                                inspection = _docker_inspection(
                                    case, status="exited" if failure == "stopped" else "running",
                                    owned=failure != "foreign", published=failure != "unpublished",
                                )
                            with (
                                mock.patch("modules.utils.llama_cpp_runtime.run_docker_command", return_value=inspection),
                                mock.patch("socket.socket") as create_socket,
                                mock.patch.object(manager, "validate_engine"),
                                mock.patch.object(manager, contract_method, return_value=make_contract()),
                                mock.patch.object(manager, "_probe_health_state", return_value=observed_health) as health,
                                mock.patch.object(manager, "_wait_for_health", return_value=True) as wait,
                                mock.patch.object(manager, "_run_compose") as compose,
                                mock.patch.object(manager, "_start_existing_managed_containers") as start,
                            ):
                                create_socket.return_value.__enter__.return_value.bind.side_effect = OSError("synthetic port conflict")
                                with self.assertRaises(LocalServiceSetupError):
                                    manager.ensure_engine(engine, settings)
                                if not cached:
                                    self.assertFalse(manager.shutdown()["gpu_release_expected"])
                            self.assertEqual((health.call_count, wait.call_count, compose.call_count, start.call_count), (0, 0, 0, 0))
                            self.assertIsNone(manager._active_engine)
                            self.assertIsNone(manager._managed_start_attempted_engine)
                            self.assertFalse(manager._readiness_cache)

    def test_spotting_cache_identity_is_separate_from_crop_contract(
        self,
    ) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        contract = _paddle_spotting_contract()

        with mock.patch.object(
            manager,
            "_inspect_managed_container",
            return_value=mock.Mock(
                owned=True, fingerprint=contract.fingerprint, image_id=contract.llama_image_id,
                readonly_model_volume=contract.volume_name, wsl_distro="",
            ),
        ), mock.patch.object(
            manager,
            "_paddle_spotting_runtime_contract",
            return_value=contract,
        ):
            identity = manager.get_ocr_cache_identity(
                "PaddleOCR VL Spotting",
                settings_page,
            )

        self.assertEqual(identity["strategy"], "paddle_spotting_full_page")
        self.assertEqual(
            identity["clip.vision.image_max_pixels"],
            PADDLE_SPOTTING_IMAGE_MAX_PIXELS,
        )
        self.assertTrue(identity["special_tokens"])
        self.assertEqual(identity["model_file"], PADDLE_SPOTTING_MODEL_NAME)
        self.assertEqual(identity["mmproj_file"], PADDLE_SPOTTING_MMPROJ_NAME)
        self.assertEqual(
            identity["mmproj_sha256"],
            PADDLE_SPOTTING_MODEL_SPECS[
                PADDLE_SPOTTING_MMPROJ_NAME
            ]["sha256"],
        )
        self.assertEqual(
            identity["llama_image_digest"],
            PADDLEOCR_SPOTTING_LLAMA_CPP_IMAGE_DIGEST,
        )
        self.assertNotEqual(
            identity["model_volume"],
            DEFAULT_PADDLE_LLAMA_MODEL_VOLUME,
        )

    def test_windows_matches_only_prepared_compose_container(self) -> None:
        for case in _MANAGED_OCR_CASES:
            engine, _, _, _, contract_method, make_contract = case
            for changes in ({}, {"fingerprint": "stale"}, {"wsl": "Ubuntu"},
                            {"writable": True}, {"image_id": "sha256:other"}, {"owned": False}):
                with self.subTest(engine=engine, changes=changes):
                    manager = LocalOCRRuntimeManager()
                    with (
                        mock.patch.object(manager, contract_method, return_value=make_contract()),
                        mock.patch("modules.utils.llama_cpp_runtime.run_docker_command",
                                   return_value=_docker_inspection(case, **changes)) as inspect_container,
                        mock.patch("modules.ocr.local_runtime.os.name", "nt"),
                    ):
                        container = manager._inspect_managed_container(engine)
                        self.assertEqual(manager._managed_containers_match_contract(engine, container), not changes)
                    self.assertEqual(inspect_container.call_count, 1)

    def test_paddle_cache_identity_is_managed_only(self) -> None:
        manager = LocalOCRRuntimeManager()
        unmanaged = _DummySettingsPage(
            paddle_url="http://192.168.0.20:28118/layout-parsing"
        )

        with mock.patch.object(
            manager,
            "_inspect_docker_image_id",
        ) as inspect_image:
            self.assertIsNone(
                manager.get_ocr_cache_identity("PaddleOCR VL", unmanaged)
            )

        inspect_image.assert_not_called()

    def test_paddle_cache_identity_includes_runtime_contract(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        contract = _paddle_contract()

        with mock.patch.object(
            manager,
            "_inspect_managed_container",
            return_value=mock.Mock(
                owned=True, fingerprint=contract.fingerprint, image_id=contract.llama_image_id,
                readonly_model_volume=contract.volume_name, wsl_distro="",
            ),
        ), mock.patch.object(
            manager,
            "_paddle_runtime_contract",
            return_value=contract,
        ):
            identity = manager.get_ocr_cache_identity(
                "PaddleOCR VL",
                settings_page,
            )

        self.assertEqual(identity["identity_schema_version"], 3)
        self.assertEqual(
            identity["llama_image_ref"],
            PADDLEOCR_LLAMA_CPP_IMAGE_REF,
        )
        self.assertEqual(
            identity["llama_image_digest"],
            PADDLEOCR_LLAMA_CPP_IMAGE_DIGEST,
        )
        self.assertEqual(identity["llama_image_id"], "sha256:llama-image-id")
        self.assertEqual(identity["model_file"], PADDLE_LLAMA_MODEL_NAME)
        self.assertEqual(identity["mmproj_file"], PADDLE_LLAMA_MMPROJ_NAME)
        self.assertEqual(
            identity["model_sha256"],
            PADDLE_LLAMA_MODEL_SPECS[PADDLE_LLAMA_MODEL_NAME]["sha256"],
        )
        self.assertEqual(identity["runtime_fingerprint"], "runtime")
        self.assertEqual(identity["command_sha256"], "command")
        self.assertEqual(identity["transport"]["prompt"], "OCR:")

    def test_paddle_cache_identity_requires_exact_managed_containers(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()

        with mock.patch.object(
            manager,
            "_inspect_managed_container",
            return_value=None,
        ), mock.patch.object(
            manager,
            "_inspect_docker_image_id",
        ) as inspect_image:
            identity = manager.get_ocr_cache_identity(
                "PaddleOCR VL",
                settings_page,
            )

        self.assertIsNone(identity)
        inspect_image.assert_not_called()

    def test_stale_owned_container_is_force_recreated_and_reverified(self) -> None:
        for case in _MANAGED_OCR_CASES:
            engine, _, _, _, contract_method, make_contract = case
            with self.subTest(engine=engine):
                manager = LocalOCRRuntimeManager()
                settings = _DummySettingsPage()
                key = manager._readiness_cache_key(engine, settings, managed=True)
                manager._readiness_cache.add(key)
                with (
                    mock.patch.object(manager, "validate_engine"),
                    mock.patch.object(manager, contract_method, return_value=make_contract()),
                    mock.patch("modules.utils.llama_cpp_runtime.run_docker_command", side_effect=[
                        _docker_inspection(case, fingerprint="stale"), _docker_inspection(case),
                    ]) as inspect_container,
                    mock.patch.object(manager, "_probe_health_state", return_value="healthy") as initial_health,
                    mock.patch.object(manager, "_wait_for_health", return_value=True) as wait,
                    mock.patch.object(manager, "_run_compose") as compose,
                ):
                    manager.ensure_engine(engine, settings)
                self.assertEqual((initial_health.call_count, wait.call_count, inspect_container.call_count), (0, 1, 2))
                self.assertEqual(compose.call_count, 1)
                self.assertEqual(compose.call_args.args, (engine, "up", "-d", "--force-recreate"))
                self.assertEqual(manager._active_engine, engine)
                self.assertIn(key, manager._readiness_cache)

    def test_exact_stopped_mangalmm_container_is_started_without_compose_up(self) -> None:
        manager = LocalOCRRuntimeManager()
        case = _MANAGED_OCR_CASES[2]
        with (
            mock.patch.object(manager, "validate_engine"),
            mock.patch.object(manager, "_mangalmm_runtime_contract", return_value=_mangalmm_contract()),
            mock.patch("modules.utils.llama_cpp_runtime.run_docker_command", side_effect=[
                _docker_inspection(case, status="exited"), _docker_inspection(case),
            ]) as inspect_container,
            mock.patch("socket.socket") as bind_probe,
            mock.patch.object(manager, "_probe_health_state", return_value="healthy") as health,
            mock.patch.object(manager, "_start_existing_managed_containers") as start,
            mock.patch.object(manager, "_wait_for_health", return_value=True) as wait,
            mock.patch.object(manager, "_run_compose") as compose,
            mock.patch.object(manager, "_log_runtime_metadata"),
        ):
            manager.ensure_engine("MangaLMM", _DummySettingsPage())
        self.assertEqual((health.call_count, start.call_count, wait.call_count, compose.call_count), (0, 1, 1, 0))
        self.assertEqual(start.call_args.args, ("MangaLMM", ["mangalmm-local-server"]))
        bind = bind_probe.return_value.__enter__.return_value.bind
        self.assertEqual(bind.call_args.args, (("127.0.0.1", 28081),))
        self.assertEqual(inspect_container.call_count, 2)
        self.assertEqual(manager._active_engine, "MangaLMM")

    def test_mangalmm_handoff_stops_runtime_before_next_gpu_stage(self) -> None:
        manager = LocalOCRRuntimeManager()
        manager._active_engine = "MangaLMM"

        with mock.patch.object(
            manager,
            "_run_compose",
        ) as run_compose, mock.patch.object(
            manager,
            "_running_managed_container_names",
            return_value=[],
        ):
            manager.release_for_handoff()

        run_compose.assert_called_once_with(
            "MangaLMM",
            "stop",
            "--timeout",
            "10",
            step_name="stop",
        )
        self.assertIsNone(manager._active_engine)

    def test_shutdown_stops_and_preserves_active_engine_containers(self) -> None:
        manager = LocalOCRRuntimeManager()
        manager._active_engine = "PaddleOCR VL"
        manager._readiness_cache.add(
            (
                "PaddleOCR VL",
                "http://127.0.0.1:18000/v1/chat/completions",
                "managed",
            )
        )

        with mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(
                 manager,
                 "_running_managed_container_names",
                 return_value=[],
             ):
            manager.shutdown()

        run_compose.assert_called_once_with(
            "PaddleOCR VL",
            "stop",
            "--timeout",
            "10",
            step_name="stop",
        )
        self.assertIsNone(manager._active_engine)
        self.assertFalse(manager._readiness_cache)

    def test_paddle_handoff_preserves_sleeping_containers(self) -> None:
        manager = LocalOCRRuntimeManager()
        manager._active_engine = "PaddleOCR VL"

        with mock.patch.object(
            manager,
            "_wait_for_paddle_llama_sleep",
            return_value=True,
        ) as wait_for_sleep, mock.patch.object(
            manager,
            "_run_compose",
        ) as run_compose:
            first_report = manager.release_for_handoff()
            second_report = manager.release_for_handoff()

        wait_for_sleep.assert_called_once_with()
        run_compose.assert_not_called()
        self.assertEqual(manager._active_engine, "PaddleOCR VL")
        self.assertTrue(manager._paddle_idle_released)
        self.assertEqual(
            first_report,
            {"runtime_state": "sleeping", "gpu_release_expected": True},
        )
        self.assertEqual(
            second_report,
            {"runtime_state": "sleeping", "gpu_release_expected": False},
        )

    def test_paddle_handoff_stops_when_sleep_is_not_confirmed(self) -> None:
        manager = LocalOCRRuntimeManager()
        manager._active_engine = "PaddleOCR VL"

        with mock.patch.object(
            manager,
            "_wait_for_paddle_llama_sleep",
            return_value=False,
        ), mock.patch.object(
            manager,
            "_run_compose",
        ) as run_compose, mock.patch.object(
            manager,
            "_running_managed_container_names",
            return_value=[],
        ):
            report = manager.release_for_handoff()

        run_compose.assert_called_once_with(
            "PaddleOCR VL",
            "stop",
            "--timeout",
            "10",
            step_name="stop",
        )
        self.assertIsNone(manager._active_engine)
        self.assertFalse(manager._paddle_idle_released)
        self.assertEqual(
            report,
            {"runtime_state": "stopped", "gpu_release_expected": True},
        )

    def test_paddle_handoff_adopts_exact_running_containers(self) -> None:
        manager = LocalOCRRuntimeManager()

        with mock.patch.object(
            manager,
            "_inspect_managed_container",
            return_value=mock.Mock(running=True, owned=True, publishes_endpoint=True),
        ), mock.patch.object(
            manager,
            "_managed_containers_match_contract",
            return_value=True,
        ), mock.patch.object(
            manager,
            "_wait_for_paddle_llama_sleep",
            return_value=True,
        ), mock.patch.object(
            manager,
            "_run_compose",
        ) as run_compose:
            manager.release_for_handoff()

        run_compose.assert_not_called()
        self.assertEqual(manager._active_engine, "PaddleOCR VL")
        self.assertTrue(manager._paddle_idle_released)

    def test_paddle_handoff_stops_stale_running_containers(self) -> None:
        manager = LocalOCRRuntimeManager()

        with mock.patch.object(
            manager,
            "_running_managed_container_names",
            return_value=[],
        ), mock.patch.object(
            manager,
            "_inspect_managed_container",
            return_value=mock.Mock(running=True, owned=True, publishes_endpoint=True),
        ), mock.patch.object(
            manager,
            "_managed_containers_match_contract",
            return_value=False,
        ), mock.patch.object(
            manager,
            "_run_compose",
        ) as run_compose, mock.patch(
            "modules.ocr.local_runtime.time.monotonic",
            side_effect=[0.0, 3.1],
        ):
            manager.release_for_handoff()

        run_compose.assert_called_once_with(
            "PaddleOCR VL",
            "stop",
            "--timeout",
            "10",
            step_name="stop",
        )
        self.assertIsNone(manager._active_engine)
        self.assertFalse(manager._paddle_idle_released)

    def test_shutdown_preserves_active_engine_until_stop_retry_succeeds(self) -> None:
        manager = LocalOCRRuntimeManager()
        manager._active_engine = "HunyuanOCR"
        manager._readiness_cache.add(
            ("HunyuanOCR", "http://127.0.0.1:28080/v1", "managed")
        )
        failure = LocalServiceSetupError(
            "stop failed",
            service_name="HunyuanOCR",
            settings_page_name="HunyuanOCR Settings",
        )

        with mock.patch.object(
            manager,
            "_run_compose",
            side_effect=[failure, None],
        ) as run_compose, mock.patch.object(
            manager,
            "_running_managed_container_names",
            return_value=[],
        ):
            with self.assertRaises(LocalServiceSetupError):
                manager.shutdown()
            self.assertEqual(manager._active_engine, "HunyuanOCR")
            manager.shutdown()

        self.assertIsNone(manager._active_engine)
        self.assertFalse(manager._readiness_cache)
        self.assertEqual(run_compose.call_count, 2)

    def test_cancelled_startup_can_stop_containers_started_by_compose(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        cancelled = OperationCancelledError("cancelled during health wait")

        with mock.patch.object(manager, "validate_engine"), \
             mock.patch.object(manager, "_probe_health_state", return_value="unavailable"), \
             mock.patch.object(manager, "_inspect_managed_container", return_value=None), \
             mock.patch("socket.socket"), \
             mock.patch.object(manager, "_wait_for_health", side_effect=cancelled), \
             mock.patch.object(manager, "_run_compose") as run_compose, \
             mock.patch.object(
                 manager,
                 "_running_managed_container_names",
                 return_value=[],
             ), mock.patch("modules.ocr.local_runtime.time.monotonic", side_effect=[0.0, 4.0]):
            with self.assertRaises(OperationCancelledError):
                manager.ensure_engine("PaddleOCR VL", settings_page)
            self.assertIsNone(manager._active_engine)
            self.assertEqual(manager._managed_start_attempted_engine, "PaddleOCR VL")
            self.assertFalse(manager._readiness_cache)
            report = manager.shutdown()
            self.assertEqual(report, {"runtime_state": "stopped", "gpu_release_expected": True})
            self.assertIsNone(manager._managed_start_attempted_engine)
            self.assertFalse(manager.shutdown()["gpu_release_expected"])

        self.assertEqual(
            run_compose.call_args_list,
            [
                mock.call("PaddleOCR VL", "up", "-d", step_name="up"),
                mock.call(
                    "PaddleOCR VL",
                    "stop",
                    "--timeout",
                    "10",
                    step_name="stop",
                ),
            ],
        )

    def test_handoff_stops_owned_loading_runtime_after_postcheck_failure(self) -> None:
        for case in (_MANAGED_OCR_CASES[0], _MANAGED_OCR_CASES[3]):
            engine, _, _, _, contract_method, make_contract = case
            with self.subTest(engine=engine):
                manager = LocalOCRRuntimeManager()
                with (
                    mock.patch.object(manager, "validate_engine"),
                    mock.patch.object(manager, contract_method, return_value=make_contract()),
                    mock.patch("modules.utils.llama_cpp_runtime.run_docker_command", side_effect=[
                        _docker_inspection(case),
                        subprocess.CompletedProcess([], 1, "[]", "Synthetic inspect failure"),
                        subprocess.CompletedProcess([], 1, "[]", "Error: No such object: paddleocr-llamacpp"),
                    ]) as inspect_container,
                    mock.patch.object(manager, "_probe_health_state", return_value="loading"),
                    mock.patch.object(manager, "_wait_for_health", return_value=True),
                    mock.patch.object(manager, "_run_compose") as compose,
                    mock.patch.object(manager, "_running_managed_container_names", return_value=[]) as running,
                    mock.patch.object(manager, "_wait_for_paddle_llama_sleep") as sleep_paddle,
                    mock.patch("modules.ocr.local_runtime.time.monotonic", side_effect=[0.0, 4.0]),
                ):
                    with self.assertRaises(LocalServiceSetupError):
                        manager.ensure_engine(engine, _DummySettingsPage())
                    self.assertIsNone(manager._active_engine)
                    self.assertEqual(manager._managed_start_attempted_engine, engine)
                    self.assertFalse(manager._readiness_cache)
                    report = manager.release_for_handoff()

                self.assertEqual(report, {"runtime_state": "stopped", "gpu_release_expected": True})
                self.assertIsNone(manager._managed_start_attempted_engine)
                self.assertEqual(inspect_container.call_count, 2)
                sleep_paddle.assert_not_called()
                running.assert_called_once_with(engine)
                self.assertEqual(compose.call_args_list, [mock.call(engine, "stop", "--timeout", "10", step_name="stop")])

    def test_prepare_requires_confirmed_cleanup_before_retry_or_engine_switch(self) -> None:
        engine = "HunyuanOCR"
        settings = _DummySettingsPage()
        cancelled = OperationCancelledError("cancelled after docker start")
        for next_engine in (engine, "PaddleOCR VL"):
            with self.subTest(next_engine=next_engine):
                manager = LocalOCRRuntimeManager()
                failure = manager._build_setup_error(engine, "Synthetic stop verification failure")
                first_container = mock.Mock(owned=True, running=False, publishes_endpoint=False)
                next_container = mock.Mock(owned=True, publishes_endpoint=True)
                with (
                    mock.patch.object(manager, "validate_engine"),
                    mock.patch.object(manager, "_inspect_managed_container", side_effect=[first_container, next_container]) as inspect_container,
                    mock.patch.object(manager, "_managed_containers_match_contract", return_value=True),
                    mock.patch.object(manager, "_assert_managed_port_available"),
                    mock.patch.object(manager, "_probe_health_state", return_value="healthy"),
                    mock.patch.object(manager, "_start_existing_managed_containers", side_effect=cancelled) as start,
                    mock.patch.object(manager, "_run_compose") as compose,
                    mock.patch.object(manager, "_running_managed_container_names", side_effect=[failure, []]),
                    mock.patch("modules.ocr.local_runtime.time.monotonic", side_effect=[0.0, 0.0, 4.0]),
                ):
                    with self.assertRaises(OperationCancelledError):
                        manager.ensure_engine(engine, settings)
                    self.assertIsNone(manager._active_engine)
                    self.assertEqual(manager._managed_start_attempted_engine, engine)
                    with self.assertRaisesRegex(LocalServiceSetupError, "Synthetic stop verification failure"):
                        manager.ensure_engine(next_engine, settings)
                    self.assertIsNone(manager._active_engine)
                    self.assertEqual(manager._managed_start_attempted_engine, engine)
                    self.assertFalse(manager._readiness_cache)
                    self.assertEqual(inspect_container.call_count, 1)
                    manager.ensure_engine(next_engine, settings)

                self.assertEqual(manager._active_engine, next_engine)
                self.assertEqual(manager._managed_start_attempted_engine, next_engine)
                self.assertEqual(manager._readiness_cache, {manager._readiness_cache_key(next_engine, settings, managed=True)})
                self.assertEqual(start.call_count, 1)
                self.assertEqual(compose.call_args_list, [mock.call(engine, "stop", "--timeout", "10", step_name="stop")] * 2)

    def test_partial_start_blocks_router_prewarm_and_load_until_cleanup(self) -> None:
        coordinator = mock.Mock()
        manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        manager._managed_start_attempted_engine = "HunyuanOCR"
        engine = "PaddleOCR VL"
        settings = _DummySettingsPage()
        failure = manager._build_setup_error("HunyuanOCR", "Synthetic stop failure")
        with (
            mock.patch.object(manager, "router_pair_for_engine", return_value=mock.sentinel.pair),
            mock.patch.object(manager, "_router_runtime_spec"),
            mock.patch.object(manager, "_release_separate_server_for_router") as release_separate,
            mock.patch.object(manager, "_ensure_router_engine") as load_router,
            mock.patch.object(manager, "_stop_engine", side_effect=[failure, None]) as stop,
        ):
            self.assertFalse(manager.prepare_engine_container(engine, settings))
            with self.assertRaisesRegex(LocalServiceSetupError, "Synthetic stop failure"):
                manager.ensure_engine(engine, settings)
            load_router.assert_not_called()
            self.assertEqual(manager._managed_start_attempted_engine, "HunyuanOCR")
            manager.ensure_engine(engine, settings)

        coordinator.prepare.assert_not_called()
        release_separate.assert_not_called()
        self.assertEqual(stop.call_args_list, [mock.call("HunyuanOCR")] * 2)
        self.assertEqual(load_router.call_count, 1)
        self.assertIsNone(manager._managed_start_attempted_engine)

    def test_cancelled_startup_cleanup_catches_late_ocr_container_start(self) -> None:
        manager = LocalOCRRuntimeManager()
        manager._managed_start_attempted_engine = "PaddleOCR VL"
        manager._active_engine = None

        with mock.patch.object(
            manager,
            "_run_compose",
        ) as run_compose, mock.patch.object(
            manager,
            "_running_managed_container_names",
            side_effect=[[], ["paddleocr-llamacpp"], []],
        ), mock.patch(
            "modules.ocr.local_runtime.time.monotonic",
            side_effect=[0.0, 0.5, 3.1],
        ), mock.patch(
            "modules.ocr.local_runtime.time.sleep",
        ):
            manager._stop_engine("PaddleOCR VL")

        self.assertEqual(run_compose.call_count, 2)

    def test_running_container_check_treats_missing_container_as_stopped(self) -> None:
        manager = LocalOCRRuntimeManager()
        missing = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="Error: No such object: paddleocr-server",
        )

        with mock.patch(
            "modules.utils.llama_cpp_runtime.run_docker_command",
            return_value=missing,
        ):
            self.assertEqual(
                manager._running_managed_container_names("PaddleOCR VL"),
                [],
            )

    def test_running_container_check_rejects_docker_inspect_failure(self) -> None:
        manager = LocalOCRRuntimeManager()
        unavailable = subprocess.CompletedProcess(
            args=[],
            returncode=1,
            stdout="",
            stderr="Cannot connect to the Docker daemon",
        )

        with mock.patch(
            "modules.utils.llama_cpp_runtime.run_docker_command",
            return_value=unavailable,
        ), self.assertRaisesRegex(
            LocalServiceSetupError,
            "could not verify",
        ):
            manager._running_managed_container_names("PaddleOCR VL")

    def test_running_container_check_rejects_invalid_inspect_state(self) -> None:
        manager = LocalOCRRuntimeManager()
        invalid = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout="unknown\n",
            stderr="",
        )

        with mock.patch(
            "modules.utils.llama_cpp_runtime.run_docker_command",
            return_value=invalid,
        ), self.assertRaisesRegex(
            LocalServiceSetupError,
            "Unexpected docker inspect state",
        ):
            manager._running_managed_container_names("PaddleOCR VL")

    def test_default_urls_are_managed(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        self.assertTrue(manager.should_manage_engine("PaddleOCR VL", settings_page))
        self.assertTrue(manager.should_manage_engine("HunyuanOCR", settings_page))
        self.assertTrue(manager.should_manage_engine("MangaLMM", settings_page))

    def test_custom_urls_are_not_managed(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage(
            paddle_url="http://192.168.0.10:28118/layout-parsing",
            hunyuan_url="http://127.0.0.1:38080/v1",
            mangalmm_url="http://127.0.0.1:38081/v1",
        )
        self.assertFalse(manager.should_manage_engine("PaddleOCR VL", settings_page))
        self.assertFalse(manager.should_manage_engine("HunyuanOCR", settings_page))
        self.assertFalse(manager.should_manage_engine("MangaLMM", settings_page))

    def test_hunyuan_env_comes_from_the_prepared_volume_contract(self) -> None:
        """HunyuanOCR도 다른 관리형 엔진처럼 준비 볼륨 계약으로 구성된다.

        과거에는 Gemma와 이름이 겹치는 일반 ``LLAMA_*`` 값을 주입해서 한쪽을
        조정하면 다른 엔진까지 바뀌었다. 이제는 엔진 전용 이름만 나온다.
        """

        manager = LocalOCRRuntimeManager()
        contract = mock.Mock()
        contract.compose_environment.return_value = {
            "HUNYUAN_OCR_LLAMA_CPP_IMAGE": "pinned@sha256:deadbeef",
            "HUNYUAN_OCR_MODEL_VOLUME": "comic-translate-hunyuanocr-models-v2",
            "HUNYUAN_OCR_LLAMA_GPU_LAYERS": "80",
        }
        with mock.patch.object(
            manager,
            "_hunyuan_ocr_runtime_contract",
            return_value=contract,
        ):
            env = manager._build_env("HunyuanOCR")
        self.assertEqual(env["LLAMA_CPP_IMAGE"], DEFAULT_LLAMA_CPP_IMAGE)
        self.assertEqual(env["HUNYUAN_OCR_LLAMA_GPU_LAYERS"], "80")
        self.assertEqual(
            env["HUNYUAN_OCR_MODEL_VOLUME"],
            "comic-translate-hunyuanocr-models-v2",
        )
        self.assertNotIn("LLAMA_N_GPU_LAYERS", env)

    def test_validate_engine_requires_docker_for_managed_mode(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        with mock.patch.object(
            manager,
            "_resolve_compose_command",
            side_effect=LocalServiceSetupError("docker missing", service_name="HunyuanOCR", settings_page_name="HunyuanOCR Settings"),
        ):
            with self.assertRaises(LocalServiceSetupError):
                manager.validate_engine("HunyuanOCR", settings_page)

    def test_probe_managed_engine_returns_healthy_without_compose_side_effects(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        with mock.patch.object(manager, "_wait_for_health", return_value=True) as wait_for_health, \
             mock.patch.object(manager, "_run_compose") as run_compose:
            result = manager.probe_managed_engine("PaddleOCR VL", settings_page)

        self.assertEqual(result, "healthy")
        wait_for_health.assert_called_once()
        self.assertEqual(
            wait_for_health.call_args.args[0],
            ("http://127.0.0.1:18000/health",),
        )
        run_compose.assert_not_called()

    def test_probe_managed_engine_returns_unavailable_without_compose_side_effects(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        with mock.patch.object(manager, "_wait_for_health", return_value=False) as wait_for_health, \
             mock.patch.object(manager, "_run_compose") as run_compose:
            result = manager.probe_managed_engine("HunyuanOCR", settings_page)

        self.assertEqual(result, "unavailable")
        wait_for_health.assert_called_once()
        run_compose.assert_not_called()

    def test_paddle_health_is_unavailable_when_llama_is_not_ready(self) -> None:
        manager = LocalOCRRuntimeManager()
        with mock.patch(
            "modules.ocr.local_runtime.urlopen",
            side_effect=OSError("connection refused"),
        ):
            state = manager._probe_health_state(
                ("http://127.0.0.1:18000/health",)
            )

        self.assertEqual(state, "unavailable")

    def test_paddle_health_is_healthy_when_llama_is_ready(self) -> None:
        manager = LocalOCRRuntimeManager()
        llama_response = mock.MagicMock()
        llama_response.__enter__.return_value.status = 200

        with mock.patch(
            "modules.ocr.local_runtime.urlopen",
            return_value=llama_response,
        ):
            state = manager._probe_health_state(
                ("http://127.0.0.1:18000/health",)
            )

        self.assertEqual(state, "healthy")

    def test_health_probe_treats_http_404_as_unavailable(self) -> None:
        manager = LocalOCRRuntimeManager()
        error = HTTPError(
            "http://127.0.0.1:18000/health",
            404,
            "Not Found",
            hdrs=None,
            fp=None,
        )

        with mock.patch(
            "modules.ocr.local_runtime.urlopen",
            side_effect=error,
        ):
            state = manager._probe_single_health_state(
                "http://127.0.0.1:18000/health"
            )

        self.assertEqual(state, "unavailable")

    def test_health_probe_treats_http_503_as_loading(self) -> None:
        manager = LocalOCRRuntimeManager()
        error = HTTPError(
            "http://127.0.0.1:18000/health",
            503,
            "Service Unavailable",
            hdrs=None,
            fp=None,
        )

        with mock.patch(
            "modules.ocr.local_runtime.urlopen",
            side_effect=error,
        ):
            state = manager._probe_single_health_state(
                "http://127.0.0.1:18000/health"
            )

        self.assertEqual(state, "loading")

    def test_wait_for_health_waits_until_every_configured_endpoint_is_ready(self) -> None:
        manager = LocalOCRRuntimeManager()
        health_urls = ("http://127.0.0.1:18000/health",)

        with mock.patch.object(
            manager,
            "_probe_health_state",
            side_effect=["loading", "healthy"],
        ) as probe_health, mock.patch("modules.ocr.local_runtime.time.sleep"):
            ready = manager._wait_for_health(
                health_urls,
                timeout_sec=2,
                engine_key="PaddleOCR VL",
                step_key="health_wait",
                message="waiting",
            )

        self.assertTrue(ready)
        self.assertEqual(
            probe_health.call_args_list,
            [mock.call(health_urls), mock.call(health_urls)],
        )

    def test_ensure_engine_waits_for_loading_runtime_before_compose_restart(self) -> None:
        case = _MANAGED_OCR_CASES[3]
        for still_running in (True, False):
            with self.subTest(still_running=still_running):
                manager = LocalOCRRuntimeManager()
                with (
                    mock.patch.object(manager, "validate_engine"),
                    mock.patch.object(manager, "_hunyuan_ocr_runtime_contract", return_value=_hunyuan_contract()),
                    mock.patch("modules.utils.llama_cpp_runtime.run_docker_command", side_effect=[
                        _docker_inspection(case),
                        _docker_inspection(case, status="running" if still_running else "exited"),
                    ]) as inspect_container,
                    mock.patch.object(manager, "_probe_health_state", return_value="loading") as health,
                    mock.patch.object(manager, "_wait_for_health", return_value=True) as wait,
                    mock.patch.object(manager, "_run_compose") as compose,
                ):
                    if still_running:
                        manager.ensure_engine("HunyuanOCR", _DummySettingsPage())
                    else:
                        with self.assertRaises(LocalServiceSetupError):
                            manager.ensure_engine("HunyuanOCR", _DummySettingsPage())
                self.assertEqual((health.call_count, wait.call_count, compose.call_count, inspect_container.call_count), (1, 1, 0, 2))
                self.assertEqual(bool(manager._readiness_cache), still_running)

    def test_ensure_engine_starts_compose_only_for_verified_absence(self) -> None:
        case = _MANAGED_OCR_CASES[0]
        engine, name, *_ = case
        missing = subprocess.CompletedProcess([], 1, "[]", f"Error: No such object: {name}")
        for result, ready in ((_docker_inspection(case), True), (missing, False),
                              (_docker_inspection(case, fingerprint="stale"), False)):
            with self.subTest(ready=ready):
                manager = LocalOCRRuntimeManager()
                settings = _DummySettingsPage()
                with (
                    mock.patch.object(manager, "validate_engine"),
                    mock.patch.object(manager, "_paddle_runtime_contract", return_value=_paddle_contract()),
                    mock.patch("modules.utils.llama_cpp_runtime.run_docker_command",
                               side_effect=[missing, result]) as inspect_container,
                    mock.patch("socket.socket"),
                    mock.patch.object(manager, "_probe_health_state") as initial_health,
                    mock.patch.object(manager, "_wait_for_health", return_value=True) as wait,
                    mock.patch.object(manager, "_run_compose") as compose,
                    mock.patch.object(manager, "_log_runtime_metadata"),
                ):
                    if ready:
                        manager.ensure_engine(engine, settings)
                    else:
                        with self.assertRaises(LocalServiceSetupError):
                            manager.ensure_engine(engine, settings)
                self.assertEqual(compose.call_count, 1)
                self.assertEqual(compose.call_args.args, (engine, "up", "-d"))
                self.assertEqual((initial_health.call_count, wait.call_count, inspect_container.call_count), (0, 1, 2))
                self.assertEqual(bool(manager._readiness_cache), ready)
                self.assertEqual(manager._active_engine, engine if ready else None)

    def test_ensure_engine_reuses_readiness_cache_for_same_engine_url(self) -> None:
        for case in _MANAGED_OCR_CASES:
            engine, name, _, _, contract_method, make_contract = case
            with self.subTest(engine=engine):
                manager = LocalOCRRuntimeManager()
                events = []
                settings = _DummySettingsPage()
                with (
                    mock.patch.object(manager, "validate_engine") as validate,
                    mock.patch.object(manager, contract_method, return_value=make_contract()),
                    mock.patch("modules.utils.llama_cpp_runtime.run_docker_command",
                               return_value=_docker_inspection(case)) as inspect_container,
                    mock.patch.object(manager, "_probe_health_state", return_value="healthy") as health,
                    mock.patch.object(manager, "_run_compose") as compose,
                ):
                    manager.ensure_engine(engine, settings, progress_callback=events.append)
                    manager.ensure_engine(engine, settings, progress_callback=events.append)
                self.assertEqual((validate.call_count, health.call_count, inspect_container.call_count, compose.call_count), (1, 2, 2, 0))
                self.assertEqual(inspect_container.call_args.args[0], ["docker", "container", "inspect", name])
                self.assertEqual(sum(bool(event.get("readiness_cache_hit")) for event in events), 1)

    def test_ensure_engine_cache_misses_when_managed_url_changes(self) -> None:
        manager = LocalOCRRuntimeManager()
        first_settings = _DummySettingsPage(
            paddle_url="http://127.0.0.1:18000/v1/chat/completions"
        )
        second_settings = _DummySettingsPage(
            paddle_url="http://127.0.0.1:18000/v1/alternate"
        )

        with mock.patch.object(manager, "should_manage_engine", return_value=True), \
             mock.patch.object(manager, "validate_engine", return_value=None), \
             mock.patch.object(manager, "_inspect_managed_container", return_value=mock.Mock(publishes_endpoint=True)), \
             mock.patch.object(manager, "_managed_containers_match_contract", return_value=True), \
             mock.patch.object(manager, "_probe_health_state", return_value="healthy") as probe_health:
            manager.ensure_engine("PaddleOCR VL", first_settings)
            manager.ensure_engine("PaddleOCR VL", second_settings)

        self.assertEqual(probe_health.call_count, 2)

    def test_ensure_engine_cache_misses_and_stops_active_runtime_when_engine_changes(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()

        with mock.patch.object(manager, "validate_engine", return_value=None), \
             mock.patch.object(manager, "_inspect_managed_container", return_value=mock.Mock(publishes_endpoint=True)), \
             mock.patch.object(manager, "_managed_containers_match_contract", return_value=True), \
             mock.patch.object(manager, "_probe_health_state", return_value="healthy") as probe_health, \
             mock.patch.object(manager, "_stop_engine") as stop_engine:
            manager.ensure_engine("PaddleOCR VL", settings_page)
            manager.ensure_engine("HunyuanOCR", settings_page)

        self.assertEqual(probe_health.call_count, 2)
        stop_engine.assert_called_once_with("PaddleOCR VL")

    def test_cancelled_ensure_engine_does_not_seed_readiness_cache(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        cancel = mock.Mock(side_effect=[True, False, False])

        with mock.patch.object(manager, "validate_engine", return_value=None), \
             mock.patch.object(manager, "_inspect_managed_container", return_value=mock.Mock(publishes_endpoint=True)), \
             mock.patch.object(manager, "_managed_containers_match_contract", return_value=True), \
             mock.patch.object(manager, "_probe_health_state", return_value="healthy") as probe_health:
            with self.assertRaises(OperationCancelledError):
                manager.ensure_engine("PaddleOCR VL", settings_page, cancel_checker=cancel)
            manager.ensure_engine("PaddleOCR VL", settings_page, cancel_checker=cancel)

        self.assertEqual(probe_health.call_count, 1)

    def test_custom_hunyuan_endpoint_bypasses_managed_validation(self) -> None:
        manager = LocalOCRRuntimeManager()
        with (
            mock.patch.object(manager, "_inspect_managed_container") as inspect_container,
            mock.patch.object(manager, "_hunyuan_ocr_runtime_contract") as seal,
            mock.patch.object(manager, "_probe_health_state") as health,
        ):
            manager.ensure_engine("HunyuanOCR", _DummySettingsPage(hunyuan_url="http://192.0.2.1:28080/v1"))
        self.assertEqual((inspect_container.call_count, seal.call_count, health.call_count), (0, 0, 0))

    def test_hunyuan_readiness_requires_the_prepared_seal(self) -> None:
        case = _MANAGED_OCR_CASES[3]
        manager = LocalOCRRuntimeManager()
        image_id = _hunyuan_contract().llama_image_id
        manifest = json.dumps({
            "schema_version": HUNYUAN_OCR_RUNTIME_MANIFEST_SCHEMA_VERSION,
            "runtime": "HunyuanOCR-llama.cpp",
            "preparation_version": HUNYUAN_OCR_RUNTIME_PREPARATION_VERSION,
            "volume_name": DEFAULT_HUNYUAN_OCR_MODEL_VOLUME,
            "ready": True,
            "source_image_id": image_id,
            "source_image_ref": HUNYUAN_OCR_LLAMA_CPP_IMAGE_REF,
            "smoke_test": {"passed": True, "device": "CUDA", "model_alias": HUNYUAN_OCR_MODEL_ALIAS},
            "files": [{"name": name, **info} for name, info in HUNYUAN_OCR_MODEL_SPECS.items()],
        }).encode()
        digest = hashlib.sha256(manifest).hexdigest()
        file_sizes = {name: spec["bytes"] for name, spec in HUNYUAN_OCR_MODEL_SPECS.items()}
        sealed = build_hunyuan_ocr_runtime_contract(
            manifest_bytes=manifest, manifest_sha256=digest, observed_file_bytes=file_sizes,
            volume_name=DEFAULT_HUNYUAN_OCR_MODEL_VOLUME, llama_image_ref=HUNYUAN_OCR_LLAMA_CPP_IMAGE_REF,
            llama_image_id=image_id, compose_file=manager._config_for("HunyuanOCR")["compose_file"],
        )
        for prepared in (True, False):
            with self.subTest(prepared=prepared):
                manager = LocalOCRRuntimeManager()
                settings = _DummySettingsPage()
                with (
                    mock.patch.object(manager, "_resolve_compose_command"),
                    mock.patch.object(manager, "_probe_hunyuan_ocr_model_volume",
                                      return_value=(manifest, digest if prepared else "0" * 64, file_sizes)) as volume,
                    mock.patch.object(manager, "_probe_health_state", return_value="healthy") as probe,
                    mock.patch("modules.utils.llama_cpp_runtime.run_docker_command",
                               return_value=_docker_inspection(case, fingerprint=sealed.fingerprint)),
                    mock.patch.object(manager, "_inspect_docker_image_id", return_value=image_id),
                    mock.patch.object(manager, "_run_compose") as compose,
                ):
                    if prepared:
                        manager.ensure_engine("HunyuanOCR", settings)
                        manager.ensure_engine("HunyuanOCR", settings)
                    else:
                        with self.assertRaises(LocalServiceSetupError):
                            manager.ensure_engine("HunyuanOCR", settings)
                self.assertEqual(volume.call_count, 1)
                self.assertEqual(probe.call_count, 2 * int(prepared))
                self.assertEqual(compose.call_count, 0)
                self.assertEqual(bool(manager._readiness_cache), prepared)

    def test_router_startup_checks_cancel_before_building_runtime_spec(self) -> None:
        manager = LocalOCRRuntimeManager()
        settings_page = _DummySettingsPage()
        with mock.patch.object(manager, "router_pair_for_engine") as pair:
            with self.assertRaises(OperationCancelledError):
                manager.ensure_engine(
                    "HunyuanOCR",
                    settings_page,
                    cancel_checker=lambda: True,
                )
        pair.assert_not_called()

    def test_cancelled_hunyuan_probe_always_cleans_named_container(self) -> None:
        manager = LocalOCRRuntimeManager()
        labels = subprocess.CompletedProcess(
            ["docker"],
            0,
            '{"comic-translate.runtime":"HunyuanOCR-llama.cpp",'
            '"comic-translate.preparation-version":"1"}',
            "",
        )
        cancelled = OperationCancelledError("cancelled")
        with mock.patch(
            "modules.utils.llama_cpp_runtime.run_docker_command",
            side_effect=[labels, cancelled],
        ), mock.patch(
            "modules.utils.llama_cpp_runtime.remove_named_container",
        ) as remove:
            with self.assertRaises(OperationCancelledError):
                manager._probe_hunyuan_ocr_model_volume(
                    volume_name="comic-translate-hunyuanocr-models-v2",
                    image_ref=DEFAULT_LLAMA_CPP_IMAGE,
                )
        self.assertEqual(remove.call_count, 2)

    def test_router_runtime_spec_reuses_process_local_contract_cache(self) -> None:
        source = inspect.getsource(LocalOCRRuntimeManager._router_runtime_spec)
        self.assertNotIn("force_refresh=True", source)
        self.assertGreaterEqual(source.count("force_refresh=False"), 4)


if __name__ == "__main__":
    unittest.main()
