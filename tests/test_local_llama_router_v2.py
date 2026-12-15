from __future__ import annotations

import copy
import errno
import json
import os
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import requests

from modules.ocr.factory import OCRFactory
from modules.ocr.local_runtime import LocalOCRRuntimeManager
from modules.ocr.processor import OCRProcessor
from modules.translation.local_runtime import LocalGemmaRuntimeManager
from modules.utils import llama_cpp_runtime
from modules.utils.exceptions import (
    LocalServiceConnectionError,
    LocalServiceResponseError,
    LocalServiceSetupError,
    OperationCancelledError,
)
from modules.utils.gpu_handoff import GPU_RELEASE_ENFORCEMENT_ENV, wait_for_global_vram_release
from modules.utils.local_llama_router.adapter import (
    DockerRouterCommandAdapter,
    RouterAdapterError,
    RouterAdapterOwnershipError,
    RouterContainerInspection,
    RouterModelSnapshot,
    RouterTerminalGpuEvidence,
)
from modules.utils.local_llama_router.contracts import (
    DEFAULT_CROP_ROUTER_ENDPOINT,
    DEFAULT_GEMMA_ROUTER_ENDPOINT,
    DEFAULT_GEMMA_ROUTER_MODEL,
    DEFAULT_SPOTTING_ROUTER_ENDPOINT,
    ROUTER_FINGERPRINT_LABEL,
    ROUTER_OWNER_LABEL,
    ROUTER_OWNER_VALUE,
    ROUTER_PAIR_LABEL,
    ROUTER_PROJECT_NAME,
    RouterModelMaterial,
    RouterRuntimeSpec,
    build_router_contract,
    classify_router_pair,
    exact_endpoint_matches,
    router_pair_for_engine_key,
)
from modules.utils.local_llama_router.coordinator import (
    LocalLlamaRouterCoordinator,
    RouterOwnershipError,
    RouterReleaseError,
    RouterSetupError,
    RouterState,
    RouterStateError,
)
from modules.utils.textblock import TextBlock
from pipeline.cache_manager import CacheManager
from pipeline.runtime_resource_arbiter import RuntimeLeaseConflictError, RuntimeResourceArbiter
from pipeline.stage_batched_processor import StageBatchedProcessor, StagePageContext


def _gpu_snapshot(
    used_mb: float,
    process_ids: set[int],
    *,
    router_worker_ids: set[int] | None = None,
    router_worker_alias: str = "PaddleOCR-VL-1.6-0.9B",
) -> dict[str, Any]:
    gpu_uuid = "GPU-router-test"
    payload = {
        "driver": {
            "available": True,
            "gpus": [{"uuid": gpu_uuid, "memory_used_mb": used_mb}],
            "primary": {"uuid": gpu_uuid, "memory_used_mb": used_mb},
        },
        "driver_processes": {
            "query_available": True,
            "rows": [
                {
                    "pid": process_id,
                    "gpu_uuid": gpu_uuid,
                    "process_name": "llama-server",
                    "memory_used_mb": used_mb,
                }
                for process_id in sorted(process_ids)
            ],
        },
    }
    if router_worker_ids is not None:
        payload["router_worker_processes"] = {
            "query_available": True,
            "rows": [
                {
                    "pid": process_id,
                    "gpu_uuid": gpu_uuid,
                    "model_alias": router_worker_alias,
                    "gpu_device_attached": True,
                }
                for process_id in sorted(router_worker_ids)
            ],
        }
    return payload


class _SequenceSampler:
    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self._samples = list(samples)
        self._last = self._samples[-1] if self._samples else _gpu_snapshot(0, set())

    def __call__(self) -> dict[str, Any]:
        if self._samples:
            self._last = self._samples.pop(0)
        return self._last


def _spec(engine_key: str = "PaddleOCR VL"):
    pair = classify_router_pair(
        engine_key,
        router_pair_for_engine_key(engine_key).ocr_endpoint,
        DEFAULT_GEMMA_ROUTER_ENDPOINT,
        DEFAULT_GEMMA_ROUTER_MODEL,
    )
    assert pair is not None
    ocr = RouterModelMaterial(
        alias=pair.ocr_alias,
        model_file="PaddleOCR-VL-1.6-GGUF.gguf",
        model_sha256="ocr-sha",
        mmproj_file="PaddleOCR-VL-1.6-GGUF-mmproj.gguf",
        mmproj_sha256="mmproj-sha",
        volume_name="ocr-volume",
        ready_manifest_sha256="ocr-manifest",
        source_fingerprint="ocr-source",
        runtime_options={"ctx-size": "4096"},
        preparation_version=1,
    )
    gemma = RouterModelMaterial(
        alias=DEFAULT_GEMMA_ROUTER_MODEL,
        model_file=DEFAULT_GEMMA_ROUTER_MODEL,
        model_sha256="gemma-sha",
        volume_name="gemma-volume",
        ready_manifest_sha256="gemma-manifest",
        source_fingerprint="gemma-source",
        runtime_options={"ctx-size": "4096"},
        preparation_version=2,
    )
    return RouterRuntimeSpec(pair=pair, ocr_model=ocr, gemma_model=gemma)


def _contract(spec: RouterRuntimeSpec, *, project: str | None = None):
    return build_router_contract(
        spec=spec,
        image_id="sha256:image-id",
        repo_digest="ghcr.io/ggml-org/llama.cpp@sha256:image-digest",
        entrypoint=("/app/llama-server",),
        binary_version="version: b10133",
        resolved_compose_config={
            "name": project or spec.pair.kind.compose_project,
            "services": {"llama-router": {"ports": [18000, 18080]}},
        },
        effective_environment={"NVIDIA_VISIBLE_DEVICES": "all"},
        port_mapping={"ocr": 18000, "gemma": 18080},
        volume_mapping={"ocr": "ocr-volume", "gemma": "gemma-volume"},
        device_mapping={"gpus": "all"},
        server_args=(
            "--models-preset",
            "/router/models.ini",
            "--models-max",
            "1",
            "--no-models-autoload",
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--metrics",
        ),
        preset_sha256="preset-sha",
    )


class _FakeAdapter:
    def __init__(self, contract) -> None:
        self.contract = contract
        self.loaded_model = ""
        self.container_running = False
        self.load_calls: list[str] = []
        self.unload_calls: list[str] = []
        self.stop_calls = 0
        self.implicit_autoload_checks = 0

    def build_contract(self, spec, **_kwargs):
        assert spec.pair == self.contract.pair
        return self.contract

    def prepare(self, contract, *, on_start=None, on_acquired=None, **_kwargs):
        if on_start is not None:
            on_start()
        self.container_running = True
        if on_acquired is not None:
            on_acquired()
        return RouterContainerInspection(
            name=contract.pair.container_name,
            exists=True,
            running=True,
            image=contract.image_ref,
            image_id=contract.image_id,
            labels=dict(contract.ownership_labels),
            command=contract.server_args,
            entrypoint=contract.entrypoint,
            ports={},
            mounts=(),
            device_requests=(),
            pid=100,
            container_id="1" * 64,
        )

    def verify_running_target(self, pair):
        assert self.container_running and pair == self.contract.pair

    def model_snapshot(self, _pair, **_kwargs):
        loaded = (self.loaded_model,) if self.loaded_model else ()
        return RouterModelSnapshot(
            loaded_models=loaded,
            loaded_count=len(loaded),
            slots_idle=True,
            slots=({"is_processing": False},),
            raw_models={},
            raw_slots={},
        )

    def load_model(self, _pair, model_alias, **_kwargs):
        if self.loaded_model:
            raise RuntimeError("second model load")
        self.loaded_model = model_alias
        self.load_calls.append(model_alias)

    def unload_model(self, _pair, model_alias, **_kwargs):
        if self.loaded_model != model_alias:
            raise RuntimeError("wrong unload")
        self.loaded_model = ""
        self.unload_calls.append(model_alias)

    def assert_implicit_autoload_rejected(self, _pair, _model_alias):
        self.implicit_autoload_checks += 1

    def stop_pair(self, _contract, **_kwargs):
        self.container_running = False
        self.stop_calls += 1

    def stop_owned_port_occupants(self, _contract, **_kwargs):
        return None

    def owned_gpu_process_ids(self, _contract):
        return frozenset({100}) if self.container_running else frozenset()

    def terminal_gpu_evidence(self, contract):
        return RouterTerminalGpuEvidence(
            container_id="1" * 64,
            started_at="router-start",
            container_pid=100,
            ownership_labels=dict(contract.ownership_labels),
            pid_namespace_hidden=False,
            host_process_ids=frozenset({100}),
            container_process_ids=frozenset({100}),
            driver_process_ids=frozenset({100}),
            worker_process_ids=frozenset(),
            gpu_uuid="GPU-router-test",
            process_evidence_available=True,
        )

    def verify_terminal_stop(self, _contract, evidence, *, require_stopped):
        assert evidence.container_id == "1" * 64
        if require_stopped:
            assert not self.container_running


class _TransientSlotsFakeAdapter(_FakeAdapter):
    """Model API has completed, but its just-started proxy is not ready yet."""

    def __init__(self, contract) -> None:
        super().__init__(contract)
        self._raised_transient_slots_error = False

    def model_snapshot(self, pair, **kwargs):
        if self.loaded_model and not self._raised_transient_slots_error:
            self._raised_transient_slots_error = True
            raise RouterAdapterError(
                "Router request failed: GET "
                f"{pair.router_base_url}/slots?model={self.loaded_model} "
                "HTTP 500: proxy error: Could not establish connection"
            )
        return super().model_snapshot(pair, **kwargs)


class _RouterSettingsPage:
    def __init__(
        self,
        *,
        crop_endpoint: str = DEFAULT_CROP_ROUTER_ENDPOINT,
        spotting_endpoint: str = DEFAULT_SPOTTING_ROUTER_ENDPOINT,
        gemma_endpoint: str = DEFAULT_GEMMA_ROUTER_ENDPOINT,
        gemma_model: str = DEFAULT_GEMMA_ROUTER_MODEL,
    ) -> None:
        self._crop_endpoint = crop_endpoint
        self._spotting_endpoint = spotting_endpoint
        self._gemma_endpoint = gemma_endpoint
        self._gemma_model = gemma_model

    def get_tool_selection(self, tool_type: str) -> str:
        return "Custom Local Server(Gemma)" if tool_type == "translator" else ""

    def get_credentials(self, provider: str) -> dict[str, str]:
        assert provider == "Custom Local Server(Gemma)"
        return {
            "api_url": self._gemma_endpoint,
            "model": self._gemma_model,
        }

    def get_paddleocr_vl_settings(self) -> dict[str, str]:
        return {"server_url": self._crop_endpoint}

    def get_paddleocr_vl_spotting_settings(self) -> dict[str, str]:
        return {"server_url": self._spotting_endpoint}


def _ocr_http_settings(engine_key, endpoint):
    settings = _RouterSettingsPage()
    get_tool = settings.get_tool_selection
    get_credentials = settings.get_credentials
    settings.get_tool_selection = lambda tool: engine_key if tool == "ocr" else get_tool(tool)
    settings.get_credentials = lambda provider: (
        {} if provider == engine_key else get_credentials(provider)
    )
    settings.get_hunyuan_ocr_settings = settings.get_mangalmm_ocr_settings = lambda: {
        "server_url": endpoint,
        "parallel_workers": 2,
        "request_timeout_sec": 7,
    }
    settings.is_gpu_enabled = lambda: False
    settings.get_ocr_result_dictionary_rules = lambda: []
    return settings


def _ocr_http_inputs(block_count=1):
    return np.zeros((64, 64, 3), dtype=np.uint8), [
        TextBlock(
            text_bbox=np.array([8 + 16 * index, 8, 22 + 16 * index, 22]),
            block_id=f"synthetic-{index}",
            text_class="text_bubble",
        )
        for index in range(block_count)
    ]


class LocalLlamaRouterContractTests(unittest.TestCase):
    def test_exact_stop_inspection_reports_safe_drift_fields(self) -> None:
        contract = _contract(_spec())
        inspection = replace(
            _FakeAdapter(contract).prepare(contract),
            ports={
                "8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18000"}],
                "8081/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18001"}],
            },
            configured_ports={
                "8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18000"}],
                "8081/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18001"}],
            },
            mounts=({
                "Type": "volume",
                "Name": "router-models",
                "Source": "/models",
                "Destination": "/models",
                "RW": False,
            },),
            status="running",
            started_at="2026-12-09T00:00:00Z",
        )
        reordered = replace(
            inspection,
            ports={key: inspection.ports[key] for key in reversed(tuple(inspection.ports))},
            configured_ports={
                key: inspection.configured_ports[key]
                for key in reversed(tuple(inspection.configured_ports))
            },
            mounts=tuple(
                dict(reversed(tuple(mount.items()))) for mount in inspection.mounts
            ),
        )
        stopped = replace(inspection, running=False, pid=None, status="exited")
        adapter = DockerRouterCommandAdapter()
        with mock.patch.object(
            adapter, "_inspect_prepared_container", return_value=inspection,
        ), mock.patch.object(
            adapter, "_inspect_container", side_effect=[reordered, reordered, stopped, stopped],
        ), mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            return_value=SimpleNamespace(returncode=0, stdout=inspection.container_id),
        ) as docker, mock.patch(
            "socket.socket", side_effect=AssertionError("unexpected socket"),
        ) as socket:
            adapter.stop_pair(contract)
            self.assertEqual(docker.call_count, 1)
            socket.assert_not_called()

        drifted = replace(
            inspection,
            ports={
                **inspection.ports,
                "8080/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18002"}],
            },
        )
        with mock.patch.object(
            adapter, "_inspect_prepared_container", return_value=inspection,
        ), mock.patch.object(adapter, "_inspect_container", return_value=drifted), mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
        ) as docker, mock.patch(
            "socket.socket", side_effect=AssertionError("unexpected socket"),
        ) as socket:
            with self.assertRaisesRegex(
                RouterAdapterOwnershipError,
                r"stage=container-id; fields=ports",
            ) as raised:
                adapter.stop_pair(contract)
            self.assertNotIn("18002", str(raised.exception))
            docker.assert_not_called()
            socket.assert_not_called()

    def test_container_inspect_requires_exact_absence_and_valid_state(self) -> None:
        adapter = DockerRouterCommandAdapter()
        name = _spec().pair.container_name
        cases = (
            (1, "[]", f"Error: No such object: {name}", False),
            (1, "", f"Error response from daemon: No such container: {name}", False),
            (1, "", f"Error: No such object: {name}-other", None),
            (1, "", f"Error: No such container: {name}\npermission denied", None),
            (1, "unexpected data", f"Error: No such object: {name}", None),
            (1, "", "error during connect: permission denied", None),
            (0, json.dumps([{"Id": "1" * 64, "Name": f"/{name}"}]), "", None),
            (0, json.dumps([{
                "Id": "1" * 64, "Name": f"/{name}", "State": {"Running": False},
            }]), "", True),
        )
        for index, (exit_code, stdout, stderr, exists) in enumerate(cases):
            with self.subTest(case=index), mock.patch(
                "modules.utils.local_llama_router.adapter.run_docker_command",
                return_value=SimpleNamespace(returncode=exit_code, stdout=stdout, stderr=stderr),
            ):
                if exists is None:
                    with self.assertRaises(RouterAdapterError):
                        adapter._inspect_container(name)
                else:
                    inspection = adapter._inspect_container(name)
                    self.assertIs(inspection.exists, exists)
                    self.assertFalse(inspection.running)

    def test_only_exact_default_endpoints_are_router_candidates(self) -> None:
        self.assertTrue(
            exact_endpoint_matches(
                DEFAULT_CROP_ROUTER_ENDPOINT,
                DEFAULT_CROP_ROUTER_ENDPOINT,
            )
        )
        rejected = (
            f"{DEFAULT_CROP_ROUTER_ENDPOINT}?probe=1",
            f"{DEFAULT_CROP_ROUTER_ENDPOINT}#fragment",
            "http://user@127.0.0.1:18000/v1/chat/completions",
            "http://localhost:18000/v1/chat/completions",
            "http://127.0.0.1:18000/v1/chat/completions/",
            "http://127.0.0.1:18001/v1/chat/completions",
        )
        for endpoint in rejected:
            with self.subTest(endpoint=endpoint):
                self.assertFalse(
                    exact_endpoint_matches(endpoint, DEFAULT_CROP_ROUTER_ENDPOINT)
                )
                self.assertIsNone(
                    classify_router_pair(
                        "PaddleOCR VL",
                        endpoint,
                        DEFAULT_GEMMA_ROUTER_ENDPOINT,
                        DEFAULT_GEMMA_ROUTER_MODEL,
                    )
                )

    def test_crop_and_spotting_have_only_their_exact_pair(self) -> None:
        crop = classify_router_pair(
            "PaddleOCR VL",
            DEFAULT_CROP_ROUTER_ENDPOINT,
            DEFAULT_GEMMA_ROUTER_ENDPOINT,
            DEFAULT_GEMMA_ROUTER_MODEL,
        )
        spotting = classify_router_pair(
            "PaddleOCR VL Spotting",
            DEFAULT_SPOTTING_ROUTER_ENDPOINT,
            DEFAULT_GEMMA_ROUTER_ENDPOINT,
            DEFAULT_GEMMA_ROUTER_MODEL,
        )
        self.assertIsNotNone(crop)
        self.assertIsNotNone(spotting)
        self.assertNotEqual(crop, spotting)
        self.assertIsNone(
            classify_router_pair(
                "PaddleOCR VL",
                DEFAULT_CROP_ROUTER_ENDPOINT,
                DEFAULT_GEMMA_ROUTER_ENDPOINT,
                "another-model.gguf",
            )
        )

    def test_manager_path_excludes_every_custom_endpoint_shape(self) -> None:
        spec = _spec()
        coordinator = LocalLlamaRouterCoordinator(
            adapter=_FakeAdapter(_contract(spec)),
            gpu_sampler=_SequenceSampler([_gpu_snapshot(0.0, set())]),
        )
        ocr_manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        gemma_manager = LocalGemmaRuntimeManager(router_coordinator=coordinator)
        ocr_manager.set_router_gemma_manager(gemma_manager)

        defaults = _RouterSettingsPage()
        self.assertIsNotNone(
            ocr_manager.router_pair_for_engine("PaddleOCR VL", defaults)
        )
        self.assertIsNotNone(
            ocr_manager.router_pair_for_engine("PaddleOCR VL Spotting", defaults)
        )
        # A directly created runtime manager has no shared coordinator and
        # must retain the legacy separate-server path, even at default URLs.
        self.assertIsNone(
            LocalOCRRuntimeManager().router_pair_for_engine(
                "PaddleOCR VL", defaults
            )
        )

        custom_crop_endpoints = (
            f"{DEFAULT_CROP_ROUTER_ENDPOINT}?probe=1",
            f"{DEFAULT_CROP_ROUTER_ENDPOINT}#fragment",
            "http://user@127.0.0.1:18000/v1/chat/completions",
            "http://localhost:18000/v1/chat/completions",
            "http://127.0.0.1:18000/v1/chat/completions/",
            "http://127.0.0.1:18001/v1/chat/completions",
        )
        for endpoint in custom_crop_endpoints:
            with self.subTest(kind="crop", endpoint=endpoint):
                self.assertIsNone(
                    ocr_manager.router_pair_for_engine(
                        "PaddleOCR VL",
                        _RouterSettingsPage(crop_endpoint=endpoint),
                    )
                )

        custom_gemma_endpoints = (
            f"{DEFAULT_GEMMA_ROUTER_ENDPOINT}?probe=1",
            f"{DEFAULT_GEMMA_ROUTER_ENDPOINT}#fragment",
            "http://user@127.0.0.1:18080/v1",
            "http://localhost:18080/v1",
            "http://127.0.0.1:18080/v1/",
            "http://127.0.0.1:18081/v1",
        )
        for endpoint in custom_gemma_endpoints:
            with self.subTest(kind="gemma", endpoint=endpoint):
                self.assertIsNone(
                    ocr_manager.router_pair_for_engine(
                        "PaddleOCR VL",
                        _RouterSettingsPage(gemma_endpoint=endpoint),
                    )
                )

    def test_router_compose_and_preset_contracts_are_explicit(self) -> None:
        pairs = (
            (
                "PaddleOCR VL",
                DEFAULT_CROP_ROUTER_ENDPOINT,
                "127.0.0.1:18000:8080",
            ),
            (
                "PaddleOCR VL Spotting",
                DEFAULT_SPOTTING_ROUTER_ENDPOINT,
                "127.0.0.1:18002:8080",
            ),
        )
        for engine_key, endpoint, expected_ocr_port in pairs:
            pair = classify_router_pair(
                engine_key,
                endpoint,
                DEFAULT_GEMMA_ROUTER_ENDPOINT,
                DEFAULT_GEMMA_ROUTER_MODEL,
            )
            assert pair is not None
            with self.subTest(pair=pair.kind.value):
                compose = pair.compose_file.read_text(encoding="utf-8")
                preset = pair.preset_file.read_text(encoding="utf-8")
                self.assertIn(expected_ocr_port, compose)
                self.assertIn("127.0.0.1:18080:8080", compose)
                self.assertIn("paddleocr-router-models:/models/ocr:ro", compose)
                self.assertIn("gemma-router-models:/models/gemma:ro", compose)
                self.assertIn("./router-models.ini:/router/models.ini:ro", compose)
                self.assertIn("--models-max", compose)
                self.assertIn('"1"', compose)
                self.assertIn("--no-models-autoload", compose)
                self.assertIn("load-on-startup = false", preset)
                self.assertIn(pair.ocr_alias, preset)
                self.assertIn(DEFAULT_GEMMA_ROUTER_MODEL, preset)

    def test_router_compose_files_all_use_local_images(self) -> None:
        for engine in ("PaddleOCR VL", "PaddleOCR VL Spotting", "HunyuanOCR", "MangaLMM"):
            with self.subTest(engine=engine):
                pair = router_pair_for_engine_key(engine)
                assert pair is not None
                self.assertIn(
                    "    pull_policy: never\n", pair.compose_file.read_text(encoding="utf-8"),
                )

    def test_build_contract_inspects_one_local_image_and_probes_without_pull(self) -> None:
        spec = _spec()
        expected = _contract(spec)
        adapter = DockerRouterCommandAdapter()
        image = {
            "Id": expected.image_id,
            "RepoDigests": [expected.repo_digest],
            "Config": {"Entrypoint": list(expected.entrypoint)},
        }
        config = {
            "name": expected.compose_project,
            "services": {"llama-router": {"command": list(expected.server_args)}},
        }
        cancel_checker = mock.Mock(return_value=False)
        with mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            return_value=SimpleNamespace(returncode=0, stdout=json.dumps([image])),
        ) as inspect, mock.patch.object(
            llama_cpp_runtime, "remove_named_container",
        ) as cleanup, mock.patch.object(
            llama_cpp_runtime, "run_docker_command",
            return_value=SimpleNamespace(returncode=0, stdout="", stderr=expected.binary_version),
        ) as run, mock.patch.object(
            adapter, "_resolved_compose_config", return_value=config,
        ) as compose_config, mock.patch.object(adapter, "_assert_resolved_compose_contract"), mock.patch.object(
            adapter, "_inspect_container", return_value=replace(_FakeAdapter(expected).prepare(expected), exists=False),
        ):
            contract = adapter.build_contract(spec, cancel_checker=cancel_checker)

        self.assertEqual([call.kwargs["project"] for call in compose_config.call_args_list], [expected.compose_project] * 2)
        self.assertEqual(contract.compose_project, expected.compose_project)
        inspect.assert_called_once_with(
            ["docker", "image", "inspect", spec.image_ref],
            check=False,
            cancel_checker=cancel_checker,
        )
        probe_name = "comic-translate-llamacpp-version-probe"
        cleanup.assert_called_once_with(probe_name)
        run.assert_called_once_with(
            [
                "docker", "run", "--name", probe_name, "--rm", "--pull", "never",
                "--entrypoint", "/app/llama-server", spec.image_ref, "--version",
            ],
            cancel_checker=cancel_checker,
        )
        self.assertEqual(contract.image_id, expected.image_id)
        self.assertEqual(contract.repo_digest, expected.repo_digest)
        self.assertEqual(contract.binary_version, expected.binary_version)

    def test_missing_router_image_reports_setup_error_before_any_pull_or_compose(self) -> None:
        spec = _spec()
        adapter = DockerRouterCommandAdapter()
        gpu_sampler = mock.Mock()
        coordinator = LocalLlamaRouterCoordinator(adapter=adapter, gpu_sampler=gpu_sampler)
        with mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            return_value=SimpleNamespace(returncode=1, stdout="", stderr="No such image"),
        ) as run, mock.patch.object(
            adapter, "_run_compose",
        ) as compose, mock.patch.object(
            llama_cpp_runtime, "remove_named_container",
        ) as cleanup, mock.patch.object(
            llama_cpp_runtime, "run_docker_command",
        ) as probe:
            with self.assertRaises(RouterSetupError) as raised:
                coordinator.prepare(spec, service="ocr")

        run.assert_called_once_with(
            ["docker", "image", "inspect", spec.image_ref], check=False, cancel_checker=None,
        )
        compose.assert_not_called()
        cleanup.assert_not_called()
        probe.assert_not_called()
        gpu_sampler.assert_not_called()
        self.assertIsInstance(raised.exception.__cause__, RouterAdapterError)
        self.assertIn("No such image", str(raised.exception))
        self.assertIn("setup BAT", str(raised.exception))

    def test_image_removed_before_version_probe_preserves_docker_error(self) -> None:
        spec = _spec()
        adapter = DockerRouterCommandAdapter()
        image = {
            "Id": "sha256:image-id",
            "RepoDigests": ["ghcr.io/ggml-org/llama.cpp@sha256:image-digest"],
            "Config": {"Entrypoint": ["/app/llama-server"]},
        }
        probe = mock.Mock(returncode=125)
        probe.communicate.return_value = ("", "No such image after inspection")
        with mock.patch.object(adapter, "_inspect_image", return_value=image), mock.patch.object(
            llama_cpp_runtime, "remove_named_container",
        ), mock.patch.object(
            llama_cpp_runtime, "resolve_docker_executable", return_value="docker",
        ), mock.patch.object(
            llama_cpp_runtime.subprocess, "Popen", return_value=probe,
        ), mock.patch.object(adapter, "_resolved_compose_config") as compose:
            with self.assertRaisesRegex(RouterAdapterError, "No such image after inspection") as raised:
                adapter.build_contract(spec)

        compose.assert_not_called()
        self.assertIn("setup BAT", str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    @staticmethod
    def _stopped_reuse_fixture(adapter, spec, *, project=None):
        contract = replace(
            _contract(spec, project=project), preset_sha256=adapter._file_sha256(spec.pair.preset_file),
        )
        ports = {"8080/tcp": [
            {"HostIp": "127.0.0.1", "HostPort": str(port)}
            for port in (spec.pair.ocr_port, spec.pair.gemma_port)
        ]}
        mounts = (
            {"Destination": "/models/ocr", "Type": "volume", "Name": contract.ocr_model.volume_name, "RW": False},
            {"Destination": "/models/gemma", "Type": "volume", "Name": contract.gemma_model.volume_name, "RW": False},
            {"Destination": "/router/models.ini", "Type": "bind", "Source": str(spec.pair.preset_file), "RW": False},
        )
        running = replace(
            _FakeAdapter(contract).prepare(contract), ports=ports, configured_ports=ports,
            mounts=mounts, device_requests=({"Capabilities": [["gpu"]]},),
            status="running", started_at="2026-01-01T00:00:02Z",
        )
        stopped = replace(
            running, ports={}, running=False, pid=None, status="exited",
            started_at="2026-01-01T00:00:01Z",
        )
        return contract, stopped, running

    def test_stopped_reuse_starts_and_stops_only_the_proven_lifecycle(self) -> None:
        adapter = DockerRouterCommandAdapter()
        contract, stopped, running = self._stopped_reuse_fixture(adapter, _spec(), project=ROUTER_PROJECT_NAME)
        other_contract = _contract(_spec("HunyuanOCR"))
        other_pair = replace(
            _FakeAdapter(other_contract).prepare(other_contract),
            container_id="2" * 64,
            status="running",
            started_at="2026-01-01T00:00:03Z",
        )
        other_ended = replace(other_pair, running=False, pid=None, status="exited")
        ended = replace(running, running=False, pid=None, status="exited")
        start = mock.Mock()
        target_state = [stopped]
        peer_state = [other_pair]

        def inspect(reference):
            if reference in (other_pair.container_id, other_pair.name):
                return peer_state[0]
            return target_state[0]

        def docker_command(command, **_kwargs):
            if command[1] == "start":
                target_state[0] = running
                return SimpleNamespace(returncode=0, stdout=running.container_id)
            if command[1] == "stop" and command[-1] == running.container_id:
                target_state[0] = ended
            if command[1] == "stop" and command[-1] == other_pair.container_id:
                peer_state[0] = other_ended
            return SimpleNamespace(returncode=0, stdout=running.container_id)

        with mock.patch.object(
            adapter, "_inspect_container", side_effect=inspect,
        ) as inspect, mock.patch.object(
            adapter, "_containers_publishing_port", side_effect=[(), (other_pair,)],
        ), mock.patch.object(
            adapter, "_assert_host_port_available",
        ), mock.patch.object(adapter, "_run_compose") as compose, mock.patch.object(
            adapter, "_wait_for_health",
        ), mock.patch.object(
            adapter, "model_snapshot", return_value=RouterModelSnapshot((), 0, True, (), {}, {}),
        ), mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            side_effect=docker_command,
        ) as docker:
            self.assertEqual(adapter.prepare(contract, on_start=start), running)
            adapter.stop_pair(contract)

        start.assert_called_once_with()
        compose.assert_not_called()
        self.assertIn(f"label=com.docker.compose.project={ROUTER_PROJECT_NAME}", docker.call_args_list[0].args[0])
        self.assertEqual(
            [
                (call.args[0][1], call.args[0][-1])
                for call in docker.call_args_list if call.args[0][1] != "ps"
            ],
            [("stop", other_pair.container_id), ("start", stopped.container_id), ("stop", stopped.container_id)],
        )
        self.assertEqual(
            [call.args[0] for call in inspect.call_args_list[1:2]],
            [other_pair.container_id],
        )
        self.assertGreaterEqual(
            [call.args[0] for call in inspect.call_args_list].count(stopped.container_id),
            6,
        )
        self.assertTrue(all(
            reference in {other_pair.container_id, other_pair.name, stopped.container_id, contract.pair.container_name}
            for reference in (call.args[0] for call in inspect.call_args_list)
        ))

    def test_stopped_reuse_does_not_stop_replacements_or_foreign_port_owners(self) -> None:
        adapter = DockerRouterCommandAdapter()
        contract, stopped, running = self._stopped_reuse_fixture(adapter, _spec())
        replacement = replace(running, container_id="2" * 64)
        foreign = replace(running, name="foreign", labels={})
        for occupants, inspections in (
            ((replacement,), [stopped]),
            ((foreign,), [stopped]),
            ((), [stopped, replacement]),
        ):
            with self.subTest(occupants=bool(occupants)):
                start = mock.Mock()
                with mock.patch.object(
                    adapter, "_inspect_container", side_effect=inspections,
                ), mock.patch.object(
                    adapter, "_containers_publishing_port", return_value=occupants,
                ), mock.patch.object(
                    adapter, "_assert_host_port_available",
                ), mock.patch(
                    "modules.utils.local_llama_router.adapter.run_docker_command",
                    return_value=SimpleNamespace(returncode=0, stdout=stopped.container_id),
                ) as docker:
                    with self.assertRaises(RouterAdapterOwnershipError):
                        adapter.prepare(contract, on_start=start)
                self.assertEqual([call.args[0][1] for call in docker.call_args_list], ["ps"])
                start.assert_not_called()

    def test_stopped_reuse_requires_exact_fingerprint_image_preset_and_published_ports(self) -> None:
        adapter = DockerRouterCommandAdapter()
        contract, stopped, _ = self._stopped_reuse_fixture(adapter, _spec())
        preset = contract.pair.preset_file
        wrong_preset = dict(stopped.mounts[-1], Source=str(preset.parent / "other" / preset.name))
        for case in (
            replace(stopped, labels={}),
            replace(stopped, image_id=""),
            replace(stopped, mounts=(*stopped.mounts[:-1], wrong_preset)),
            replace(stopped, configured_ports={"8080/tcp": []}),
            replace(stopped, started_at=""),
        ):
            with self.subTest(case=case):
                self.assertFalse(adapter._can_reuse_stopped_container(case, contract))
        self.assertTrue(adapter._can_reuse_stopped_container(stopped, contract))
        if preset.drive:
            desktop_path = f"/run/desktop/mnt/host/{preset.drive[0].lower()}/{preset.as_posix()[3:]}"
            desktop_mounts = (*stopped.mounts[:-1], dict(stopped.mounts[-1], Source=desktop_path))
            self.assertTrue(adapter._can_reuse_stopped_container(replace(stopped, mounts=desktop_mounts), contract))

    def test_unproven_stopped_reuse_retains_lease_without_stopping_a_lifecycle(self) -> None:
        spec = _spec()
        for case in ("cancelled", "inspect_failed", "replaced_lifecycle", "port_stop_failed"):
            with self.subTest(case=case):
                adapter = DockerRouterCommandAdapter()
                contract, stopped, running = self._stopped_reuse_fixture(adapter, spec)
                coordinator = LocalLlamaRouterCoordinator(adapter=adapter, gpu_sampler=lambda: _gpu_snapshot(100, set()))
                arbiter = RuntimeResourceArbiter()
                cancel = OperationCancelledError("cancelled after submission")
                success = SimpleNamespace(returncode=0, stdout=running.container_id)
                failure = RouterAdapterError("start inspection failed")
                port_failure = RouterAdapterError("other pair stop failed")
                other_contract = _contract(_spec("HunyuanOCR"))
                other_pair = replace(
                    _FakeAdapter(other_contract).prepare(other_contract),
                    container_id="2" * 64, status="running", started_at="peer-start",
                )
                replacement = replace(running, started_at="2026-01-01T00:00:03Z")
                reusing = [stopped, stopped]
                outcomes = {
                    "cancelled": ((), [*reusing, running], cancel),
                    "inspect_failed": ((), [*reusing, failure, running], success),
                    "replaced_lifecycle": ((), [*reusing, running, replacement], success),
                    "port_stop_failed": ((other_pair,), [stopped, other_pair, other_pair, failure], port_failure),
                }
                occupants, inspections, result = outcomes[case]
                with mock.patch.object(adapter, "build_contract", return_value=contract), mock.patch.object(
                    adapter, "_inspect_container", side_effect=inspections,
                ) as inspect, mock.patch.object(
                    adapter, "_containers_publishing_port", return_value=occupants,
                ), mock.patch.object(adapter, "_assert_host_port_available"), mock.patch.object(
                    adapter, "_run_compose",
                ) as compose, mock.patch.object(adapter, "_wait_for_health"), mock.patch.object(
                    adapter, "model_snapshot", return_value=RouterModelSnapshot((), 0, True, (), {}, {}),
                ), mock.patch(
                    "modules.utils.local_llama_router.adapter.run_docker_command",
                    side_effect=[success, result],
                ) as docker:
                    with self.assertRaises(RouterReleaseError) as raised:
                        coordinator.prepare(spec, arbiter=arbiter, service="ocr")
                compose.assert_not_called()
                if case == "port_stop_failed":
                    self.assertIs(raised.exception.__cause__, port_failure)
                    self.assertIs(raised.exception._cleanup_error, failure)
                    self.assertEqual(inspect.call_args.args, (other_pair.container_id,))
                    self.assertEqual(docker.call_count, 2)
                    self.assertEqual(docker.call_args.args[0][1], "stop")
                    self.assertEqual(docker.call_args.args[0][-1], other_pair.container_id)
                else:
                    self.assertEqual([call.args[0][1] for call in docker.call_args_list], ["ps", "start"])
                self.assertEqual(arbiter.snapshot().active_model, "ocr")
                self.assertEqual(coordinator.snapshot().state, RouterState.RELEASE_FAILED)

    def test_prepare_starts_with_local_image_only(self) -> None:
        contract = _contract(_spec())
        adapter = DockerRouterCommandAdapter()
        adapter._compose_command = ("docker", "compose")
        cancel_checker = mock.Mock(return_value=False)
        inspection = _FakeAdapter(contract).prepare(contract)
        start = mock.Mock()
        before = replace(inspection, exists=False, running=False, container_id="")
        with mock.patch.object(
            adapter, "stop_owned_port_occupants",
        ) as stop, mock.patch.object(
            adapter, "_inspect_container", side_effect=[before, before, inspection],
        ), mock.patch.object(
            adapter, "_assert_container_contract",
        ), mock.patch.object(
            adapter, "_wait_for_health",
        ) as health, mock.patch.object(
            adapter, "model_snapshot", return_value=RouterModelSnapshot((), 0, True, (), {}, {}),
        ) as snapshot, mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            return_value=SimpleNamespace(returncode=0, stdout=""),
        ) as run, mock.patch.object(
            adapter, "_merged_environment", side_effect=dict,
        ):
            self.assertIs(adapter.prepare(
                contract, on_start=start, cancel_checker=cancel_checker,
            ), inspection)

        self.assertEqual([call.args[0][1] for call in run.call_args_list], ["ps", "ps", "compose"])
        self.assertIn(f"label=com.docker.compose.project={contract.compose_project}", run.call_args_list[0].args[0])
        self.assertEqual(run.call_args.args[0][2:4], ["--project-name", contract.compose_project])
        self.assertEqual(
            run.call_args.args[0][-7:], ["up", "-d", "--no-deps", "--force-recreate", "--pull", "never", "llama-router"],
        )
        self.assertIs(run.call_args.kwargs["cancel_checker"], cancel_checker)
        self.assertEqual(stop.call_count, 1)
        self.assertEqual(start.call_count, 1)
        health.assert_called_once_with(contract.pair, cancel_checker=cancel_checker)
        snapshot.assert_called_once_with(contract.pair)

    def test_compose_project_conflicts_block_start_before_claiming_ownership(self) -> None:
        scoped = _contract(_spec("HunyuanOCR"))
        legacy = _contract(_spec(), project=ROUTER_PROJECT_NAME)
        crop = _FakeAdapter(legacy).prepare(legacy)
        stopped_crop = replace(crop, running=False, pid=None)
        absent = replace(_FakeAdapter(scoped).prepare(scoped), exists=False, running=False, container_id="")
        extra = "2" * 64
        for contract, named, project_rows, occupants in (
            (legacy, stopped_crop, [f"{crop.container_id}\n{extra}"], ()),
            (scoped, absent, ["", extra], ()),
            (scoped, absent, [""], (crop,)),
        ):
            with self.subTest(project=contract.compose_project, occupants=bool(occupants)):
                adapter = DockerRouterCommandAdapter()
                start = mock.Mock()
                with mock.patch.object(
                    adapter, "_inspect_container", return_value=named,
                ), mock.patch.object(
                    adapter, "_containers_publishing_port", return_value=occupants,
                ), mock.patch.object(adapter, "_assert_host_port_available"), mock.patch(
                    "modules.utils.local_llama_router.adapter.run_docker_command",
                    side_effect=[SimpleNamespace(returncode=0, stdout=rows) for rows in project_rows],
                ) as docker:
                    with self.assertRaisesRegex(RouterAdapterOwnershipError, "unexpected object|legacy Compose peer"):
                        adapter.prepare(contract, on_start=start)
                self.assertEqual([call.args[0][1] for call in docker.call_args_list], ["ps"] * len(project_rows))
                start.assert_not_called()

    def test_fingerprint_carries_all_runtime_ownership_inputs(self) -> None:
        contract = _contract(_spec())
        payload = contract.payload()
        self.assertEqual(payload["image"]["id"], "sha256:image-id")
        self.assertEqual(payload["image"]["repo_digest"], "ghcr.io/ggml-org/llama.cpp@sha256:image-digest")
        self.assertEqual(payload["ocr_model"]["ready_manifest_sha256"], "ocr-manifest")
        self.assertEqual(payload["gemma_model"]["ready_manifest_sha256"], "gemma-manifest")
        self.assertEqual(payload["ocr_model"]["mmproj_sha256"], "mmproj-sha")
        self.assertEqual(payload["preset_sha256"], "preset-sha")
        self.assertEqual(payload["command_sha256"], contract.command_sha256)
        self.assertIn("resolved_compose_config", payload)
        self.assertIn("device_mapping", payload)
        self.assertIn("ownership_labels", payload)

    def test_resolved_compose_contract_rejects_a_writable_model_mount(self) -> None:
        spec = _spec()
        config = {
            "services": {
                "llama-router": {
                    "container_name": spec.pair.container_name,
                    "labels": {
                        ROUTER_OWNER_LABEL: ROUTER_OWNER_VALUE,
                        ROUTER_PAIR_LABEL: spec.pair.kind.value,
                    },
                    "ports": [
                        {
                            "host_ip": "127.0.0.1",
                            "published": "18000",
                            "target": 8080,
                            "protocol": "tcp",
                        },
                        {
                            "host_ip": "127.0.0.1",
                            "published": "18080",
                            "target": 8080,
                            "protocol": "tcp",
                        },
                    ],
                    "volumes": [
                        {
                            "source": "paddleocr-router-models",
                            "target": "/models/ocr",
                            "read_only": True,
                        },
                        {
                            "source": "gemma-router-models",
                            "target": "/models/gemma",
                            "read_only": True,
                        },
                        {
                            "source": "/repo/router-models.ini",
                            "target": "/router/models.ini",
                            "read_only": True,
                        },
                    ],
                    "environment": {
                        "NVIDIA_VISIBLE_DEVICES": "all",
                        "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
                    },
                    "gpus": [{"count": -1}],
                }
            },
            "volumes": {
                "paddleocr-router-models": {
                    "external": True,
                    "name": spec.ocr_model.volume_name,
                },
                "gemma-router-models": {
                    "external": True,
                    "name": spec.gemma_model.volume_name,
                },
            },
        }
        adapter = DockerRouterCommandAdapter()

        adapter._assert_resolved_compose_contract(spec, config)
        writable = copy.deepcopy(config)
        writable["services"]["llama-router"]["volumes"][0]["read_only"] = False

        with self.assertRaisesRegex(RouterAdapterError, "read-only"):
            adapter._assert_resolved_compose_contract(spec, writable)

    def test_running_container_contract_rejects_a_writable_model_mount(self) -> None:
        contract = _contract(_spec())
        inspection = RouterContainerInspection(
            name=contract.pair.container_name,
            exists=True,
            running=True,
            image=contract.image_ref,
            image_id=contract.image_id,
            labels=dict(contract.ownership_labels),
            command=contract.server_args,
            entrypoint=contract.entrypoint,
            ports={
                "8080/tcp": [
                    {"HostIp": "127.0.0.1", "HostPort": "18000"},
                    {"HostIp": "127.0.0.1", "HostPort": "18080"},
                ]
            },
            mounts=(
                {
                    "Type": "volume",
                    "Name": contract.ocr_model.volume_name,
                    "Destination": "/models/ocr",
                    "RW": False,
                },
                {
                    "Type": "volume",
                    "Name": contract.gemma_model.volume_name,
                    "Destination": "/models/gemma",
                    "RW": False,
                },
                {
                    "Type": "bind",
                    "Source": "/repo/router-models.ini",
                    "Destination": "/router/models.ini",
                    "RW": False,
                },
            ),
            device_requests=({"Capabilities": [["gpu"]]},),
            pid=100,
            container_id="1" * 64,
        )
        adapter = DockerRouterCommandAdapter()

        adapter._assert_container_contract(inspection, contract)
        writable = replace(
            inspection,
            mounts=(
                {
                    "Type": "volume",
                    "Name": contract.ocr_model.volume_name,
                    "Destination": "/models/ocr",
                    "RW": True,
                },
                *inspection.mounts[1:],
            ),
        )

        with self.assertRaisesRegex(RouterAdapterError, "read-only"):
            adapter._assert_container_contract(writable, contract)

    def test_owned_gpu_process_ids_include_host_and_container_namespaces(self) -> None:
        spec = _spec()
        contract = _contract(spec)
        adapter = DockerRouterCommandAdapter()
        inspection = RouterContainerInspection(
            name=contract.pair.container_name,
            exists=True,
            running=True,
            image=contract.image_ref,
            image_id=contract.image_id,
            labels=dict(contract.ownership_labels),
            command=contract.server_args,
            entrypoint=contract.entrypoint,
            ports={},
            mounts=(),
            device_requests=(),
            pid=26502,
            container_id="1" * 64,
        )
        with mock.patch.object(
            adapter,
            "_inspect_container",
            return_value=inspection,
        ), mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            side_effect=[
                SimpleNamespace(returncode=0, stdout="PID\n26363\n26502\n"),
                SimpleNamespace(returncode=0, stdout="PID\n1\n28\n"),
            ],
        ):
            process_ids = adapter.owned_gpu_process_ids(contract)

        self.assertEqual(process_ids, frozenset({1, 28, 26363, 26502}))

    def test_router_get_retries_a_stale_keep_alive_connection_only_once(self) -> None:
        session = mock.MagicMock()
        response = mock.MagicMock()
        response.status_code = 200
        response.json.return_value = {"data": []}
        session.request.side_effect = [
            requests.ConnectionError("stale keep-alive socket"),
            response,
        ]
        adapter = DockerRouterCommandAdapter(request_session=session)

        payload = adapter._request_payload(
            "GET",
            "http://127.0.0.1:18000/models",
            timeout_sec=5.0,
        )

        self.assertEqual(payload, {"data": []})
        self.assertEqual(session.request.call_count, 2)
        session.close.assert_called_once_with()

    def test_router_post_does_not_retry_a_connection_error(self) -> None:
        session = mock.MagicMock()
        session.request.side_effect = requests.ConnectionError("connection reset")
        adapter = DockerRouterCommandAdapter(request_session=session)

        with self.assertRaisesRegex(RouterAdapterError, "Router request failed: POST"):
            adapter._request_payload(
                "POST",
                "http://127.0.0.1:18000/models/load",
                json_payload={"model": "model"},
                timeout_sec=5.0,
            )

        session.request.assert_called_once()
        session.close.assert_not_called()

    def test_direct_listener_is_an_explicit_ownership_error(self) -> None:
        adapter = DockerRouterCommandAdapter()
        probe = mock.MagicMock()
        probe.bind.side_effect = OSError(errno.EADDRINUSE, "Address already in use")

        with mock.patch(
            "modules.utils.local_llama_router.adapter.socket.socket",
            return_value=probe,
        ):
            with self.assertRaisesRegex(
                RouterAdapterOwnershipError,
                "direct or unowned",
            ):
                adapter._assert_host_port_available(
                    18080,
                    cancel_checker=None,
                    timeout_sec=0.0,
                )

        probe.close.assert_called_once_with()

    def test_owned_container_gpu_snapshot_keeps_namespace_pid_with_na_memory(self) -> None:
        spec = _spec()
        contract = _contract(spec)
        adapter = DockerRouterCommandAdapter()
        inspection = RouterContainerInspection(
            name=contract.pair.container_name,
            exists=True,
            running=True,
            image=contract.image_ref,
            image_id=contract.image_id,
            labels=dict(contract.ownership_labels),
            command=contract.server_args,
            entrypoint=contract.entrypoint,
            ports={},
            mounts=(),
            device_requests=(),
            pid=26502,
            container_id="1" * 64,
        )
        with mock.patch.object(
            adapter,
            "_inspect_container",
            return_value=inspection,
        ), mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            side_effect=[
                SimpleNamespace(
                    returncode=0,
                    stdout="0, GPU-router, RTX, 12282, 2584, 9698, 0, 0\n",
                ),
                SimpleNamespace(
                    returncode=0,
                    stdout="28, GPU-router, [Not Found], [N/A]\n",
                ),
            ],
        ):
            report = adapter.gpu_snapshot(contract)

        self.assertTrue(report["driver"]["available"])
        self.assertEqual(report["driver"]["primary"]["memory_used_mb"], 2584)
        self.assertEqual(report["driver_processes"]["rows"][0]["pid"], 28)
        self.assertIsNone(report["driver_processes"]["rows"][0]["memory_used_mb"])

    def test_router_gpu_snapshot_falls_back_to_exact_dxg_worker_identity(self) -> None:
        spec = _spec()
        contract = _contract(spec)
        adapter = DockerRouterCommandAdapter()
        inspection = RouterContainerInspection(
            name=contract.pair.container_name,
            exists=True,
            running=True,
            image=contract.image_ref,
            image_id=contract.image_id,
            labels=dict(contract.ownership_labels),
            command=contract.server_args,
            entrypoint=contract.entrypoint,
            ports={},
            mounts=(),
            device_requests=(),
            pid=26502,
            container_id="1" * 64,
        )
        with mock.patch.object(
            adapter,
            "_inspect_container",
            return_value=inspection,
        ), mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            side_effect=[
                SimpleNamespace(
                    returncode=0,
                    stdout="0, GPU-router, RTX, 12282, 11742, 540, 0, 0\n",
                ),
                SimpleNamespace(returncode=0, stdout=""),
                SimpleNamespace(
                    returncode=0,
                    stdout=(
                        "67 /app/llama-server --alias gemma-4-26B-IQ4_NL.gguf "
                        "--model /models/gemma/gemma-4-26B-IQ4_NL.gguf\n"
                    ),
                ),
                SimpleNamespace(returncode=0, stdout="/dev/dxg\n"),
            ],
        ):
            report = adapter.gpu_snapshot(contract)

        workers = report["router_worker_processes"]
        self.assertTrue(workers["query_available"])
        self.assertEqual(workers["rows"][0]["pid"], 67)
        self.assertEqual(
            workers["rows"][0]["model_alias"],
            DEFAULT_GEMMA_ROUTER_MODEL,
        )
        self.assertTrue(workers["rows"][0]["gpu_device_attached"])


class LocalLlamaRouterCoordinatorTests(unittest.TestCase):
    def test_prepare_before_activation_preserves_foreign_port_error(self) -> None:
        spec = _spec()
        contract = _contract(spec)
        adapter = DockerRouterCommandAdapter()
        arbiter = RuntimeResourceArbiter()
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter, gpu_sampler=lambda: _gpu_snapshot(100, set()),
        )
        foreign = replace(_FakeAdapter(contract).prepare(contract), labels={})
        with mock.patch.object(adapter, "build_contract", return_value=contract), mock.patch.object(
            adapter, "_containers_publishing_port", return_value=(foreign,),
        ), mock.patch.object(
            adapter, "_inspect_container", return_value=_FakeAdapter(contract).prepare(contract),
        ), mock.patch.object(adapter, "_run_compose") as compose, mock.patch.object(
            adapter, "_stop_inspection",
        ) as stop, mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            return_value=SimpleNamespace(returncode=0, stdout=foreign.container_id),
        ):
            with self.assertRaises(RouterOwnershipError):
                coordinator.prepare(spec, arbiter=arbiter, service="ocr")

        self.assertEqual(compose.call_count, 0)
        self.assertEqual(stop.call_count, 0)
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertIsNone(arbiter.snapshot().active_model)

    def test_partial_prepare_releases_only_after_exact_stop_is_proven(self) -> None:
        spec = _spec()
        contract, _, running = LocalLlamaRouterContractTests._stopped_reuse_fixture(
            DockerRouterCommandAdapter(), spec,
        )
        name = spec.pair.container_name
        container_id = "1" * 64
        startup_error = RouterAdapterError("synthetic up failure")
        for outcome in ("stopped", "stop_raced_exit", "missing", "inspect_failed", "stop_failed", "proof_failed"):
            with self.subTest(outcome=outcome):
                adapter = DockerRouterCommandAdapter()
                adapter._compose_command = ("docker", "compose")
                arbiter = RuntimeResourceArbiter()
                coordinator = LocalLlamaRouterCoordinator(
                    adapter=adapter, gpu_sampler=lambda: _gpu_snapshot(100, set()),
                )
                phase = "before"
                stops = []

                def docker(command, **_kwargs):
                    nonlocal phase
                    if command[1] == "ps":
                        return SimpleNamespace(returncode=0, stdout="", stderr="")
                    if command[1] == "compose":
                        phase = "partial"
                        self.assertNotEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)
                        self.assertIsNone(coordinator.current_pair_for_gemma(
                            spec.pair.gemma_endpoint, DEFAULT_GEMMA_ROUTER_MODEL,
                        ))
                        raise startup_error
                    if command[1] == "stop":
                        stops.append(command[-1])
                        if outcome == "stop_failed":
                            return SimpleNamespace(returncode=1, stdout="", stderr="synthetic stop failure")
                        phase = "stopped"
                        return SimpleNamespace(returncode=int(outcome == "stop_raced_exit"), stdout="", stderr="")
                    if command[1] in ("top", "exec"):
                        return SimpleNamespace(returncode=0, stdout="100", stderr="")
                    self.assertIn("inspect", command[:3])
                    target = command[-1]
                    self.assertIn(target, (name, container_id))
                    if phase == "before" or outcome == "missing":
                        return SimpleNamespace(returncode=1, stdout="[]", stderr=f"Error: No such object: {target}")
                    if outcome == "inspect_failed" or (outcome == "proof_failed" and phase == "stopped"):
                        return SimpleNamespace(returncode=1, stdout="", stderr="synthetic Docker access failure")
                    payload = [{
                        "Id": container_id, "Name": f"/{name}",
                        "State": {
                            "Running": phase != "stopped", "StartedAt": running.started_at,
                            "Status": "exited" if phase == "stopped" else "running",
                            "Pid": 0 if phase == "stopped" else running.pid,
                        },
                        "Config": {
                            "Labels": dict(contract.ownership_labels),
                            "Cmd": running.command, "Entrypoint": running.entrypoint,
                        },
                        "Image": running.image_id,
                        "Mounts": running.mounts,
                        "HostConfig": {
                            "PortBindings": running.configured_ports,
                            "DeviceRequests": running.device_requests,
                        },
                    }]
                    return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

                with mock.patch.object(adapter, "build_contract", return_value=contract), mock.patch.object(
                    adapter, "stop_owned_port_occupants",
                ), mock.patch.object(adapter, "gpu_snapshot", return_value=_gpu_snapshot(200, {100})), mock.patch.object(
                    adapter, "_merged_environment", side_effect=dict,
                ), mock.patch(
                    "modules.utils.local_llama_router.adapter.run_docker_command", side_effect=docker,
                ):
                    clean = outcome in {"stopped", "stop_raced_exit", "missing"}
                    with self.assertRaises(RouterSetupError if clean else RouterReleaseError) as raised:
                        coordinator.prepare(spec, arbiter=arbiter, service="ocr")
                    self.assertIs(raised.exception.__cause__, startup_error)
                    if clean:
                        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                        self.assertIsNone(arbiter.snapshot().active_model)
                    else:
                        self.assertIn("cleanup", str(raised.exception))
                        self.assertEqual(coordinator.snapshot().state, RouterState.RELEASE_FAILED)
                        self.assertEqual(arbiter.snapshot().states["ocr"], "release_failed")
                        self.assertEqual(arbiter.snapshot().active_model, "ocr")
                        with self.assertRaises(RuntimeLeaseConflictError):
                            with arbiter.model_start(arbiter.token("gemma")):
                                self.fail("started a second lease with unverified release")
                    self.assertEqual(stops, [] if outcome in {"missing", "inspect_failed"} else [container_id])

    def test_preexisting_owned_stop_failure_retains_only_its_exact_id(self) -> None:
        spec = _spec()
        contract = _contract(spec)
        existing = _FakeAdapter(contract).prepare(contract)
        adapter = DockerRouterCommandAdapter()
        arbiter = RuntimeResourceArbiter()
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter, gpu_sampler=lambda: _gpu_snapshot(100, set()),
        )
        startup_error = RouterAdapterError("synthetic preflight stop failure")
        cleanup_error = RouterAdapterError("synthetic cleanup access failure")
        absent = replace(existing, exists=False, running=False)
        with mock.patch.object(adapter, "build_contract", return_value=contract), mock.patch.object(
            adapter, "_containers_publishing_port", return_value=(existing,),
        ), mock.patch.object(
            adapter, "_inspect_container", side_effect=[existing, cleanup_error, absent, absent],
        ) as inspect, mock.patch.object(
            adapter, "_run_compose",
        ) as compose, mock.patch.object(
            adapter, "_stop_inspection", side_effect=startup_error,
        ) as stop, mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command",
            return_value=SimpleNamespace(returncode=0, stdout=existing.container_id),
        ):
            with self.assertRaises(RouterReleaseError) as raised:
                coordinator.prepare(spec, arbiter=arbiter, service="ocr")
            self.assertIs(raised.exception.__cause__, startup_error)
            self.assertIs(raised.exception._cleanup_error, cleanup_error)
            self.assertEqual(arbiter.snapshot().active_model, "ocr")
            evidence = coordinator.stop(arbiter=arbiter, service="ocr")

        self.assertEqual(compose.call_count, 0)
        self.assertEqual(stop.call_count, 1)
        self.assertTrue(evidence.container_stopped)
        self.assertIsNone(arbiter.snapshot().active_model)
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertEqual(
            [call.args[0] for call in inspect.call_args_list],
            [spec.pair.container_name, *([existing.container_id] * 3)],
        )

    def test_prepare_cleanup_keeps_previous_or_replacement_container_untouched(self) -> None:
        spec = _spec()
        contract = _contract(spec)
        name = spec.pair.container_name
        original = _FakeAdapter(contract).prepare(contract)
        released = replace(original, exists=False, running=False)
        for case in ("previous", "foreign", "replacement"):
            with self.subTest(case=case):
                adapter = DockerRouterCommandAdapter()
                arbiter = RuntimeResourceArbiter()
                coordinator = LocalLlamaRouterCoordinator(
                    adapter=adapter, gpu_sampler=lambda: _gpu_snapshot(100, set()),
                )
                before = replace(released, container_id="")
                if case == "previous":
                    # A valid older fingerprint takes the Compose recreation path.
                    before = replace(
                        original, running=False, pid=None, status="exited", started_at="previous-start",
                        labels={**original.labels, ROUTER_FINGERPRINT_LABEL: "a" * 64},
                    )
                target = original if case != "foreign" else replace(original, labels={})
                if case == "replacement":
                    # 처음 확인한 ID는 사라졌고 이름은 다른 객체가 가져갔다.
                    responses = [before, before, target, released, released, released]
                else:
                    responses = [before, before, target, target]
                with mock.patch.object(adapter, "build_contract", return_value=contract), mock.patch.object(
                    adapter, "stop_owned_port_occupants",
                ), mock.patch.object(
                    adapter, "_inspect_container", side_effect=responses,
                ) as inspect, mock.patch.object(
                    adapter, "_run_compose",
                    side_effect=None if case == "replacement" else RouterAdapterError("synthetic up failure"),
                ), mock.patch.object(
                    adapter, "_assert_container_contract",
                ), mock.patch.object(
                    adapter, "_wait_for_health", side_effect=RouterAdapterError("synthetic readiness failure"),
                ), mock.patch.object(adapter, "_stop_inspection") as stop, mock.patch(
                    "modules.utils.local_llama_router.adapter.run_docker_command",
                    return_value=SimpleNamespace(returncode=0, stdout=before.container_id),
                ):
                    clean = case == "replacement"
                    with self.assertRaises(RouterSetupError if clean else RouterReleaseError):
                        coordinator.prepare(spec, arbiter=arbiter, service="ocr")
                    self.assertEqual(stop.call_count, 0)
                    self.assertEqual(arbiter.snapshot().active_model, None if clean else "ocr")
                    self.assertEqual(
                        [call.args[0] for call in inspect.call_args_list],
                        [name, name, name, *([original.container_id] * 2)] if clean else [name, name, name],
                    )

    def test_late_prepare_cancellation_keeps_cause_when_cleanup_fails(self) -> None:
        for cleanup_fails in (False, True):
            with self.subTest(cleanup_fails=cleanup_fails):
                spec, adapter, coordinator = self._coordinator(stopped=True)
                arbiter = RuntimeResourceArbiter()
                read_snapshot = adapter.model_snapshot
                coordinator._gpu_sampler = _SequenceSampler([
                    _gpu_snapshot(100, set()), _gpu_snapshot(200, {100}), _gpu_snapshot(100, set()),
                ])
                cleanup_error = RouterAdapterError("synthetic stop failure")

                def cancel_after_read(pair):
                    result = read_snapshot(pair)
                    self.assertEqual(coordinator.snapshot().state, RouterState.PREPARING)
                    arbiter.cancel_generation()
                    return result

                with mock.patch.object(adapter, "model_snapshot", side_effect=cancel_after_read):
                    if cleanup_fails:
                        with mock.patch.object(adapter, "stop_pair", side_effect=cleanup_error):
                            with self.assertRaises(RouterReleaseError) as raised:
                                coordinator.prepare(spec, arbiter=arbiter, service="ocr")
                        self.assertIs(raised.exception._cleanup_error, cleanup_error)
                        self.assertIsInstance(raised.exception.__cause__, OperationCancelledError)
                    else:
                        with self.assertRaises(OperationCancelledError):
                            coordinator.prepare(spec, arbiter=arbiter, service="ocr")
                self.assertEqual(
                    coordinator.snapshot().state,
                    RouterState.RELEASE_FAILED if cleanup_fails else RouterState.IDLE,
                )
                self.assertEqual(arbiter.snapshot().active_model, "ocr" if cleanup_fails else None)

    def _coordinator(
        self, *, stopped: bool = False, bad_release: bool = False, engine_key: str = "PaddleOCR VL"
    ):
        spec = _spec(engine_key)
        adapter = _FakeAdapter(_contract(spec))
        after_used = 108.0 if stopped else 250.0
        after_pids = set() if stopped else {100}
        if bad_release:
            after_used = 900.0
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, set()),  # before container prepare
                _gpu_snapshot(200.0, {100}),  # after container, before model load
                _gpu_snapshot(1200.0, {100}),  # loaded worker attribution
                _gpu_snapshot(1200.0, {100}),  # immediately before unload
                _gpu_snapshot(after_used, after_pids),  # release gate
            ]
        )
        return spec, adapter, LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
        )

    def test_router_gpu_return_respects_explicit_enforcement_for_both_release_paths(self) -> None:
        for loaded in (True, False):
            for strict in (False, True):
                with self.subTest(loaded=loaded, strict=strict):
                    spec, adapter, coordinator = self._coordinator(stopped=True)
                    arbiter = RuntimeResourceArbiter()
                    if loaded:
                        coordinator.load(spec, spec.ocr_model.alias, arbiter=arbiter, service="ocr")
                    else:
                        coordinator.prepare(spec, arbiter=arbiter, service="ocr")

                    absent = {"observed": False, "status": "unavailable"}
                    with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: "1" if strict else ""}), mock.patch(
                        "modules.utils.local_llama_router.coordinator.wait_for_router_vram_release",
                        return_value=absent,
                    ), mock.patch(
                        "modules.utils.local_llama_router.coordinator.wait_for_router_container_stop_release",
                        return_value=absent,
                    ):
                        if strict:
                            with self.assertRaises(RouterReleaseError):
                                coordinator.finish(arbiter=arbiter, service="ocr", stop_container=True)
                            self.assertEqual(coordinator.snapshot().state, RouterState.RELEASE_FAILED)
                            if loaded:
                                self.assertEqual(arbiter.snapshot().active_model, "ocr")
                        else:
                            evidence = coordinator.finish(arbiter=arbiter, service="ocr", stop_container=True)
                            self.assertFalse(evidence.verified)
                            self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                            self.assertIsNone(arbiter.snapshot().active_model)
                    self.assertFalse(adapter.container_running)

    def test_terminal_gpu_capture_failure_does_not_skip_unload_or_stop(self) -> None:
        for loaded in (False, True):
            with self.subTest(loaded=loaded):
                spec, adapter, coordinator = self._coordinator(stopped=True)
                arbiter = RuntimeResourceArbiter()
                if loaded:
                    coordinator.load(
                        spec, spec.ocr_model.alias, arbiter=arbiter, service="ocr"
                    )
                else:
                    coordinator.prepare(spec, arbiter=arbiter, service="ocr")

                absent = {"observed": False, "status": "unavailable"}
                with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}), mock.patch.object(
                    adapter,
                    "terminal_gpu_evidence",
                    side_effect=RouterAdapterError("process query unavailable"),
                ), mock.patch(
                    "modules.utils.local_llama_router.coordinator.wait_for_router_vram_release",
                    return_value=absent,
                ), mock.patch(
                    "modules.utils.local_llama_router.coordinator.wait_for_router_container_stop_release",
                    return_value=absent,
                ):
                    if loaded:
                        with self.assertRaises(RouterReleaseError):
                            coordinator.finish(arbiter=arbiter, service="ocr", stop_container=True)
                    else:
                        result = coordinator.finish(arbiter=arbiter, service="ocr", stop_container=True)
                        self.assertFalse(result.verified)

                self.assertEqual(adapter.stop_calls, 1)
                self.assertFalse(adapter.container_running)
                if loaded:
                    self.assertEqual(adapter.unload_calls, [spec.ocr_model.alias])
                self.assertEqual(coordinator.snapshot().state, RouterState.RELEASE_FAILED)
                self.assertEqual(arbiter.snapshot().active_model, "ocr")
                with self.assertRaises(RuntimeLeaseConflictError):
                    coordinator.load(spec, spec.gemma_model.alias, arbiter=arbiter, service="gemma")

    def test_workerless_release_signal_is_limited_to_confirmed_zero_model_cleanup(self) -> None:
        for case, zero_model_cleanup, gpu_uuid, expected in (
            ("confirmed zero-model", True, "GPU-router-test", True),
            ("forced cleanup", False, "GPU-router-test", False),
            ("missing GPU UUID", True, "", False),
        ):
            with self.subTest(case=case):
                spec, adapter, coordinator = self._coordinator(stopped=True)
                coordinator.prepare(spec, service="ocr")
                evidence = replace(
                    adapter.terminal_gpu_evidence(coordinator._contract),
                    host_process_ids=frozenset(),
                    driver_process_ids=frozenset(),
                    worker_process_ids=frozenset(),
                    gpu_uuid=gpu_uuid,
                )
                releases = []

                def capture_release(*_args, **kwargs):
                    releases.append(kwargs)
                    return {"observed": True, "status": "observed"}

                with mock.patch.object(
                    adapter, "terminal_gpu_evidence", return_value=evidence
                ), mock.patch(
                    "modules.utils.local_llama_router.coordinator.wait_for_router_container_stop_release",
                    side_effect=capture_release,
                ):
                    if zero_model_cleanup:
                        coordinator._stop_container_without_model_locked(
                            coordinator._contract,
                            cancel_checker=None,
                        )
                    else:
                        coordinator._force_stop_container_locked(
                            coordinator._contract,
                            cancel_checker=None,
                        )

                self.assertEqual(adapter.stop_calls, 1)
                self.assertEqual(
                    releases[0]["allow_hidden_worker_empty_delta"],
                    False,
                )
                self.assertEqual(
                    releases[0]["verified_zero_model_idle_stop"],
                    expected,
                )
                self.assertEqual(
                    releases[0]["container_stop_verified"],
                    expected,
                )

    def test_stopped_retry_reuses_original_terminal_evidence(self) -> None:
        spec, adapter, coordinator = self._coordinator(stopped=True)
        coordinator.prepare(spec, service="ocr")
        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: "1"}), mock.patch(
            "modules.utils.local_llama_router.coordinator.wait_for_router_container_stop_release",
            return_value={"observed": False, "status": "timeout"},
        ):
            with self.assertRaises(RouterReleaseError):
                coordinator.finish(service="ocr", stop_container=True)

        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}), mock.patch.object(
            adapter,
            "terminal_gpu_evidence",
            side_effect=AssertionError("retry replaced the original evidence"),
        ), mock.patch(
            "modules.utils.local_llama_router.coordinator.wait_for_router_container_stop_release",
            return_value={"observed": True, "status": "observed"},
        ):
            coordinator.finish(service="ocr", stop_container=True)

        self.assertEqual(adapter.stop_calls, 2)
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)

    def test_normal_release_keeps_container_at_zero_loaded_models(self) -> None:
        spec, adapter, coordinator = self._coordinator()
        arbiter = RuntimeResourceArbiter()

        coordinator.load(
            spec,
            spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )
        released = coordinator.unload(
            model_alias=spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )

        self.assertFalse(released.container_stopped)
        self.assertEqual(released.loaded_count, 0)
        self.assertTrue(released.slots_idle)
        self.assertTrue(released.vram["observed"])
        self.assertTrue(released.verified)
        self.assertEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)
        self.assertEqual(coordinator.snapshot().loaded_count, 0)
        self.assertTrue(adapter.container_running)
        self.assertEqual(adapter.load_calls, [spec.ocr_model.alias])
        self.assertEqual(adapter.unload_calls, [spec.ocr_model.alias])
        self.assertEqual(adapter.implicit_autoload_checks, 0)

    def test_idempotent_loaded_ensure_does_not_create_a_second_arbiter_lease(self) -> None:
        spec, adapter, coordinator = self._coordinator()
        stage_arbiter = RuntimeResourceArbiter()
        incidental_arbiter = RuntimeResourceArbiter()

        coordinator.load(
            spec,
            DEFAULT_GEMMA_ROUTER_MODEL,
            arbiter=stage_arbiter,
            service="gemma",
        )
        returned = coordinator.load(
            spec,
            DEFAULT_GEMMA_ROUTER_MODEL,
            arbiter=incidental_arbiter,
            service="gemma",
        )

        self.assertEqual(returned.fingerprint, adapter.contract.fingerprint)
        self.assertEqual(stage_arbiter.snapshot().active_model, "gemma")
        self.assertIsNone(incidental_arbiter.snapshot().active_model)
        self.assertEqual(adapter.load_calls, [DEFAULT_GEMMA_ROUTER_MODEL])
        self.assertEqual(coordinator.snapshot().model_generation, 1)

    def test_router_cache_identities_advance_after_each_model_unload(self) -> None:
        spec = _spec()
        adapter = _FakeAdapter(_contract(spec))
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=_SequenceSampler(
                [
                    _gpu_snapshot(100.0, set()),
                    _gpu_snapshot(200.0, {100}),
                    _gpu_snapshot(1200.0, {100}),
                    _gpu_snapshot(1200.0, {100}),
                    _gpu_snapshot(250.0, {100}),
                    _gpu_snapshot(250.0, {100}),
                    _gpu_snapshot(1300.0, {100}),
                    _gpu_snapshot(1300.0, {100}),
                    _gpu_snapshot(250.0, {100}),
                ]
            ),
            router_release_timeout_sec=0.0,
        )
        ocr_manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        gemma_manager = LocalGemmaRuntimeManager(router_coordinator=coordinator)
        ocr_manager.set_router_gemma_manager(gemma_manager)
        settings = _RouterSettingsPage()

        coordinator.load(spec, spec.ocr_model.alias, service="ocr")
        ocr_before = ocr_manager.get_ocr_cache_identity(
            "PaddleOCR VL",
            settings,
        )
        assert ocr_before is not None
        coordinator.unload(model_alias=spec.ocr_model.alias, service="ocr")
        ocr_after = ocr_manager.get_ocr_cache_identity(
            "PaddleOCR VL",
            settings,
        )
        assert ocr_after is not None
        self.assertEqual(
            ocr_after["router_model_generation"],
            ocr_before["router_model_generation"] + 1,
        )

        coordinator.load(spec, DEFAULT_GEMMA_ROUTER_MODEL, service="gemma")
        gemma_manager.set_router_spec(spec)
        gemma_manager._router_pair = spec.pair
        gemma_before = gemma_manager.get_translation_cache_identity(settings)
        assert gemma_before is not None
        coordinator.unload(
            model_alias=DEFAULT_GEMMA_ROUTER_MODEL,
            service="gemma",
        )
        gemma_after = gemma_manager.get_translation_cache_identity(settings)
        assert gemma_after is not None
        self.assertEqual(
            gemma_after["router_model_generation"],
            gemma_before["router_model_generation"] + 1,
        )

    def test_load_waits_for_owned_gpu_worker_attribution(self) -> None:
        spec = _spec()
        adapter = _FakeAdapter(_contract(spec))
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, set()),
                _gpu_snapshot(200.0, set()),
                _gpu_snapshot(1200.0, set()),
                _gpu_snapshot(1200.0, {100}),
            ]
        )
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
            router_attribution_timeout_sec=1.0,
        )

        coordinator.load(spec, spec.ocr_model.alias, service="ocr")

        self.assertEqual(coordinator.snapshot().state, RouterState.OCR_LOADED)
        self.assertEqual(adapter.load_calls, [spec.ocr_model.alias])

    def test_load_retries_only_the_short_model_slots_proxy_race(self) -> None:
        spec = _spec()
        adapter = _TransientSlotsFakeAdapter(_contract(spec))
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, set()),
                _gpu_snapshot(200.0, {100}),
                _gpu_snapshot(1200.0, {100}),
            ]
        )
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
        )

        coordinator.load(spec, spec.ocr_model.alias, service="ocr")

        self.assertTrue(adapter._raised_transient_slots_error)
        self.assertEqual(coordinator.snapshot().state, RouterState.OCR_LOADED)
        self.assertEqual(adapter.load_calls, [spec.ocr_model.alias])

    def test_wsl_dxg_worker_identity_allows_only_the_requested_model(self) -> None:
        spec = _spec()
        adapter = _FakeAdapter(_contract(spec))
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, set(), router_worker_ids=set()),
                _gpu_snapshot(200.0, set(), router_worker_ids=set()),
                _gpu_snapshot(
                    1200.0,
                    set(),
                    router_worker_ids={100},
                    router_worker_alias=spec.ocr_model.alias,
                ),
                _gpu_snapshot(
                    1200.0,
                    set(),
                    router_worker_ids={100},
                    router_worker_alias=spec.ocr_model.alias,
                ),
                _gpu_snapshot(250.0, set(), router_worker_ids=set()),
            ]
        )
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
        )

        coordinator.load(spec, spec.ocr_model.alias, service="ocr")
        released = coordinator.unload(
            model_alias=spec.ocr_model.alias,
            service="ocr",
        )

        self.assertTrue(released.verified)
        self.assertEqual(
            released.vram["before_process_source"],
            "router-worker-dxg",
        )

    def test_wsl_dxg_worker_identity_rejects_a_wrong_model_alias(self) -> None:
        spec = _spec()
        adapter = _FakeAdapter(_contract(spec))
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, set(), router_worker_ids=set()),
                _gpu_snapshot(200.0, set(), router_worker_ids=set()),
                _gpu_snapshot(
                    1200.0,
                    set(),
                    router_worker_ids={100},
                    router_worker_alias=DEFAULT_GEMMA_ROUTER_MODEL,
                ),
                _gpu_snapshot(
                    1200.0,
                    set(),
                    router_worker_ids={100},
                    router_worker_alias=DEFAULT_GEMMA_ROUTER_MODEL,
                ),
                _gpu_snapshot(108.0, set(), router_worker_ids=set()),
            ]
        )
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
            router_attribution_timeout_sec=0.0,
        )

        # 기본값은 강건성 우선이다. WSL의 NVML 호환 계층이 worker 를 보고하지
        # 않아도 모델은 적재됐으므로 기동을 막지 않는다.
        coordinator.load(spec, spec.ocr_model.alias, service="ocr")
        self.assertEqual(coordinator.snapshot().loaded_model, spec.ocr_model.alias)

        # 진단용 강제를 켜면 예전처럼 실패한다.
        adapter2 = _FakeAdapter(_contract(spec))
        sampler2 = _SequenceSampler(
            [
                _gpu_snapshot(108.0, set()),
                _gpu_snapshot(108.0, set()),
                _gpu_snapshot(
                    1200.0,
                    set(),
                    router_worker_ids={100},
                    router_worker_alias=DEFAULT_GEMMA_ROUTER_MODEL,
                ),
                _gpu_snapshot(1200.0, set()),  # The WSL worker remains hidden from the host.
                _gpu_snapshot(108.0, set()),
            ]
        )
        coordinator2 = LocalLlamaRouterCoordinator(
            adapter=adapter2,
            gpu_sampler=sampler2,
            router_release_timeout_sec=0.0,
            router_attribution_timeout_sec=0.0,
        )
        hidden = replace(
            adapter2.terminal_gpu_evidence(adapter2.contract),
            pid_namespace_hidden=True, host_process_ids=frozenset(),
        )
        with mock.patch.object(adapter2, "terminal_gpu_evidence", return_value=hidden), mock.patch(
            "modules.utils.local_llama_router.coordinator."
            "gpu_release_enforcement_enabled",
            return_value=True,
        ):
            with self.assertRaisesRegex(RouterSetupError, "GPU worker"):
                coordinator2.load(spec, spec.ocr_model.alias, service="ocr")
        self.assertEqual(adapter2.stop_calls, 1)
        self.assertEqual(coordinator2.snapshot().state, RouterState.IDLE)

    def test_kept_container_release_allows_only_owned_worker_pid_to_disappear(self) -> None:
        spec = _spec()
        adapter = _FakeAdapter(_contract(spec))
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, {10}),
                _gpu_snapshot(200.0, {10}),
                _gpu_snapshot(1200.0, {10, 100}),
                _gpu_snapshot(1200.0, {10, 100}),
                _gpu_snapshot(250.0, {10}),
            ]
        )
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
        )
        arbiter = RuntimeResourceArbiter()
        coordinator.load(
            spec,
            spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )

        released = coordinator.unload(
            model_alias=spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )

        self.assertTrue(released.verified)
        self.assertEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)

    def test_terminal_release_stops_owned_container_and_returns_to_baseline(self) -> None:
        spec, adapter, coordinator = self._coordinator(stopped=True)
        arbiter = RuntimeResourceArbiter()
        coordinator.load(
            spec,
            DEFAULT_GEMMA_ROUTER_MODEL,
            arbiter=arbiter,
            service="gemma",
        )

        released = coordinator.unload(
            model_alias=DEFAULT_GEMMA_ROUTER_MODEL,
            arbiter=arbiter,
            service="gemma",
            stop_container=True,
        )

        self.assertTrue(released.container_stopped)
        self.assertTrue(released.vram["observed"])
        self.assertTrue(released.verified)
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertFalse(adapter.container_running)
        self.assertEqual(adapter.stop_calls, 1)

    def test_release_failure_keeps_arbiter_ownership_and_blocks_next_load(self) -> None:
        # 이 두 테스트는 RELEASE_FAILED 상태 기계 자체가 대상이다. 그 상태는 진단용
        # 강제를 켰을 때만 도달하므로 여기서 명시적으로 켠다.
        patcher = mock.patch(
            "modules.utils.local_llama_router.coordinator."
            "gpu_release_enforcement_enabled",
            return_value=True,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        spec, _adapter, coordinator = self._coordinator(bad_release=True)
        arbiter = RuntimeResourceArbiter()
        coordinator.load(
            spec,
            spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )

        with self.assertRaises(RouterReleaseError):
            coordinator.unload(
                model_alias=spec.ocr_model.alias,
                arbiter=arbiter,
                service="ocr",
            )

        self.assertEqual(coordinator.snapshot().state, RouterState.RELEASE_FAILED)
        self.assertIsNotNone(coordinator.snapshot().release_evidence)
        self.assertFalse(coordinator.snapshot().release_evidence.verified)
        self.assertEqual(arbiter.snapshot().active_model, "ocr")
        with self.assertRaises(RuntimeLeaseConflictError):
            coordinator.load(
                spec,
                DEFAULT_GEMMA_ROUTER_MODEL,
                arbiter=arbiter,
                service="gemma",
            )

    def test_failed_model_release_can_only_recover_through_terminal_stop(self) -> None:
        # 이 두 테스트는 RELEASE_FAILED 상태 기계 자체가 대상이다. 그 상태는 진단용
        # 강제를 켰을 때만 도달하므로 여기서 명시적으로 켠다.
        patcher = mock.patch(
            "modules.utils.local_llama_router.coordinator."
            "gpu_release_enforcement_enabled",
            return_value=True,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        spec = _spec()
        adapter = _FakeAdapter(_contract(spec))
        sampler = _SequenceSampler(
            [
                _gpu_snapshot(100.0, set()),
                _gpu_snapshot(200.0, {100}),
                _gpu_snapshot(1200.0, {100}),
                _gpu_snapshot(1200.0, {100}),
                _gpu_snapshot(900.0, {100}),
                _gpu_snapshot(900.0, {100}),
                _gpu_snapshot(108.0, set()),
            ]
        )
        coordinator = LocalLlamaRouterCoordinator(
            adapter=adapter,
            gpu_sampler=sampler,
            router_release_timeout_sec=0.0,
        )
        arbiter = RuntimeResourceArbiter()
        coordinator.load(
            spec,
            spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )

        with self.assertRaises(RouterReleaseError):
            coordinator.unload(
                model_alias=spec.ocr_model.alias,
                arbiter=arbiter,
                service="ocr",
            )

        failed = coordinator.snapshot()
        self.assertEqual(failed.state, RouterState.RELEASE_FAILED)
        self.assertIsNotNone(failed.release_evidence)
        self.assertFalse(failed.release_evidence.verified)
        self.assertEqual(arbiter.snapshot().active_model, "ocr")

        recovered = coordinator.stop(arbiter=arbiter, service="ocr")

        self.assertIsNotNone(recovered)
        self.assertTrue(recovered.verified)
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertIsNone(arbiter.snapshot().active_model)
        self.assertFalse(adapter.container_running)

    def test_unload_drains_http_lease_without_holding_command_lock(self) -> None:
        spec, adapter, coordinator = self._coordinator()
        arbiter = RuntimeResourceArbiter()
        coordinator.load(
            spec,
            spec.ocr_model.alias,
            arbiter=arbiter,
            service="ocr",
        )
        lease_started = threading.Event()
        release_lease = threading.Event()
        unload_done = threading.Event()
        failures: list[BaseException] = []

        def request() -> None:
            try:
                with coordinator.inference_lease(
                    pair=spec.pair,
                    model_alias=spec.ocr_model.alias,
                ):
                    lease_started.set()
                    release_lease.wait(timeout=2.0)
            except BaseException as exc:  # pragma: no cover - assertion below
                failures.append(exc)

        def unload() -> None:
            try:
                coordinator.unload(
                    model_alias=spec.ocr_model.alias,
                    arbiter=arbiter,
                    service="ocr",
                )
            except BaseException as exc:  # pragma: no cover - assertion below
                failures.append(exc)
            finally:
                unload_done.set()

        request_thread = threading.Thread(target=request)
        request_thread.start()
        self.assertTrue(lease_started.wait(timeout=1.0))
        unload_thread = threading.Thread(target=unload)
        unload_thread.start()
        time.sleep(0.15)
        self.assertEqual(adapter.unload_calls, [])
        self.assertFalse(unload_done.is_set())
        release_lease.set()
        request_thread.join(timeout=2.0)
        unload_thread.join(timeout=2.0)

        self.assertFalse(request_thread.is_alive())
        self.assertFalse(unload_thread.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(adapter.unload_calls, [spec.ocr_model.alias])

    def test_hunyuan_http_workers_keep_router_leases_after_stage_cancellation(self) -> None:
        engine_key = "HunyuanOCR"
        spec, adapter, coordinator = self._coordinator(engine_key=engine_key)
        arbiter = RuntimeResourceArbiter()
        coordinator.load(spec, spec.ocr_model.alias, arbiter=arbiter, service="ocr")
        manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        manager.set_router_gemma_manager(LocalGemmaRuntimeManager)
        manager._router_pair = spec.pair
        settings = _ocr_http_settings(engine_key, spec.pair.ocr_endpoint)
        cancelled, both_posted, release_responses = (threading.Event() for _ in range(3))
        main = SimpleNamespace(
            local_ocr_runtime_manager=manager,
            settings_page=settings,
            is_current_task_cancelled=cancelled.is_set,
            lang_mapping={},
        )
        processor = object.__new__(StageBatchedProcessor)
        processor.main_page = main
        processor.cache_manager = CacheManager()
        processor._ensure_source_image = mock.Mock()
        processor._record_source_unit_roster = mock.Mock()
        image, blocks = _ocr_http_inputs(3)
        page = StagePageContext(
            image_path="synthetic-page",
            image_name="synthetic-page",
            source_lang="Japanese",
            target_lang="Korean",
            image=image,
            blk_list=blocks,
        )
        post_threads = []
        page_threads = []
        post_lock = threading.Lock()

        def run_page():
            page_threads.append(threading.get_ident())
            return processor._run_primary_ocr(
                page, {"primary_ocr_engine": engine_key, "normalized_ocr_mode": "hunyuanocr"}
            )

        def post(url, *, json, headers, timeout):
            self.assertEqual(url, f"{spec.pair.ocr_endpoint}/chat/completions")
            self.assertEqual(timeout, 7)
            with post_lock:
                post_threads.append(threading.get_ident())
                if len(post_threads) == 2:
                    both_posted.set()
            self.assertTrue(release_responses.wait(5))
            return SimpleNamespace(status_code=200, json=lambda: {})

        with (
            mock.patch.dict(OCRFactory._engines, {}, clear=True),
            mock.patch.object(requests, "post", post),
            ThreadPoolExecutor(max_workers=2) as executor,
        ):
            page_result = executor.submit(run_page)
            try:
                self.assertTrue(both_posted.wait(5))
                cancelled.set()
                with self.assertRaises(OperationCancelledError):
                    page_result.result(timeout=2)
                active_after_cancel = coordinator.snapshot().active_requests
                unload = executor.submit(
                    coordinator.unload, model_alias=spec.ocr_model.alias, arbiter=arbiter, service="ocr"
                )
                deadline = time.monotonic() + 2
                while (
                    coordinator.snapshot().state != RouterState.DRAINING
                    and not unload.done()
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.01)
                self.assertEqual(adapter.unload_calls, [])
                self.assertEqual(active_after_cancel, 2)
                self.assertEqual(coordinator.snapshot().state, RouterState.DRAINING)
                self.assertFalse(unload.done())
            finally:
                cancelled.set()
                release_responses.set()
            self.assertTrue(unload.result(timeout=2).verified)

        self.assertEqual(coordinator.snapshot().active_requests, 0)
        self.assertEqual(adapter.unload_calls, [spec.ocr_model.alias])
        self.assertEqual(len(post_threads), 2)
        self.assertEqual(len(set(post_threads) | set(page_threads)), 3)

    def test_mangalmm_stream_lease_closes_before_non_streaming_recovery(self) -> None:
        engine_key = "MangaLMM"
        spec, _adapter, coordinator = self._coordinator(engine_key=engine_key)
        coordinator.load(spec, spec.ocr_model.alias, service="ocr")
        manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        manager.set_router_gemma_manager(LocalGemmaRuntimeManager)
        manager._router_pair = spec.pair
        settings = _ocr_http_settings(engine_key, spec.pair.ocr_endpoint)
        main = SimpleNamespace(settings_page=settings, local_ocr_runtime_manager=manager, lang_mapping={})
        image, blocks = _ocr_http_inputs()

        for outcome in ("recover", "disconnect", "bad_sse", "http_error", "post_timeout"):
            with self.subTest(outcome=outcome), mock.patch.dict(OCRFactory._engines, {}, clear=True):
                phases = []

                def observe(phase):
                    phases.append(phase)
                    self.assertEqual(coordinator.snapshot().active_requests, 1)

                def iter_lines(*, decode_unicode):
                    self.assertTrue(decode_unicode)
                    observe("body")
                    if outcome == "disconnect":
                        raise requests.ConnectionError("synthetic stream interruption")
                    if outcome == "bad_sse":
                        yield "data: invalid"
                    else:
                        yield 'data: {"choices":[{"finish_reason":"length","delta":{"content":"["}}]}'
                        observe("end")

                def post(_url, *, json, headers, timeout, stream=False):
                    self.assertEqual(timeout, 7)
                    observe("stream_post" if stream else "recovery_post")
                    if outcome == "post_timeout":
                        raise requests.Timeout("synthetic timeout")
                    if stream:
                        return SimpleNamespace(
                            status_code=503 if outcome == "http_error" else 200,
                            json=lambda: {},
                            iter_lines=iter_lines,
                            close=lambda: observe("close"),
                        )
                    response = '[{"bbox_2d":[8,8,22,22],"text_content":"テスト文字列"}]'
                    return SimpleNamespace(
                        status_code=200,
                        json=lambda: {"choices": [{"message": {"content": response}, "finish_reason": "stop"}]},
                    )

                processor = OCRProcessor()
                with mock.patch.object(manager, "ensure_engine"):
                    processor.initialize(main, "Japanese")
                with mock.patch.object(requests, "post", post):
                    if outcome == "recover":
                        processor.process(image, blocks)
                        self.assertEqual(phases, ["stream_post", "body", "end", "close", "recovery_post"])
                    else:
                        expected = (
                            LocalServiceConnectionError
                            if outcome in {"disconnect", "post_timeout"}
                            else LocalServiceResponseError
                        )
                        with self.assertRaises(expected):
                            processor.process(image, blocks)
                        self.assertEqual(phases[-1], "stream_post" if outcome == "post_timeout" else "close")
                self.assertEqual(coordinator.snapshot().active_requests, 0)

    def test_http_ocr_router_requires_loaded_model_and_custom_endpoints_do_not(self) -> None:
        for engine_key in ("HunyuanOCR", "MangaLMM"):
            spec, adapter, coordinator = self._coordinator(engine_key=engine_key)
            manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
            manager.set_router_gemma_manager(LocalGemmaRuntimeManager)
            for managed in (True, False):
                with self.subTest(engine=engine_key, managed=managed), mock.patch.dict(
                    OCRFactory._engines, {}, clear=True,
                ):
                    endpoint = spec.pair.ocr_endpoint if managed else "http://ocr.example.invalid/v1"
                    settings = _ocr_http_settings(engine_key, endpoint)
                    main = SimpleNamespace(
                        settings_page=settings, local_ocr_runtime_manager=manager, lang_mapping={},
                    )
                    image, blocks = _ocr_http_inputs()
                    posts = []

                    def post(url, **_kwargs):
                        posts.append(url)
                        self.assertEqual(coordinator.snapshot().active_requests, 0)
                        raise requests.Timeout("synthetic timeout")

                    processor = OCRProcessor()
                    with mock.patch.object(manager, "_ensure_router_engine"):
                        processor.initialize(main, "Japanese")
                    expected = LocalServiceSetupError if managed else LocalServiceConnectionError
                    with mock.patch.object(requests, "post", post), self.assertRaises(expected):
                        processor.process(image, blocks)
                    self.assertEqual(posts, [] if managed else [f"{endpoint}/chat/completions"])
                    self.assertEqual(adapter.load_calls, [])
                    self.assertEqual(adapter.unload_calls, [])


class LocalLlamaRouterManagerBoundaryTests(unittest.TestCase):
    def test_router_owner_service_uses_the_loaded_gemma_lease(self) -> None:
        spec = _spec()
        coordinator = mock.MagicMock()
        coordinator.snapshot.return_value = SimpleNamespace(
            loaded_model=DEFAULT_GEMMA_ROUTER_MODEL,
        )
        manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        manager._active_engine = "PaddleOCR VL"
        manager._router_spec = spec

        self.assertEqual(manager._router_owner_service("paddleocr_vl"), "gemma")

    def test_custom_ocr_selection_terminally_finishes_a_stale_router_pair(self) -> None:
        spec = _spec()
        manager = LocalOCRRuntimeManager(router_coordinator=mock.MagicMock())
        manager._router_pair = spec.pair
        manager._active_engine = "PaddleOCR VL"

        with mock.patch.object(
            manager,
            "router_pair_for_engine",
            return_value=None,
        ), mock.patch.object(manager, "_router_finish") as finish, mock.patch.object(
            manager,
            "_deactivate_active_engine",
        ):
            manager.ensure_engine(
                "PaddleOCR VL",
                _RouterSettingsPage(crop_endpoint="http://localhost:18000/v1/chat/completions"),
                runtime_service="paddleocr_vl",
            )

        finish.assert_called_once_with(
            stop_container=True,
            resource_arbiter=None,
            runtime_service="paddleocr_vl",
            cancel_checker=None,
        )

    def test_crop_to_spotting_transition_terminally_finishes_first_pair(self) -> None:
        crop_spec = _spec()
        spotting_pair = classify_router_pair(
            "PaddleOCR VL Spotting",
            DEFAULT_SPOTTING_ROUTER_ENDPOINT,
            DEFAULT_GEMMA_ROUTER_ENDPOINT,
            DEFAULT_GEMMA_ROUTER_MODEL,
        )
        assert spotting_pair is not None
        coordinator = mock.MagicMock()
        manager = LocalOCRRuntimeManager(router_coordinator=coordinator)
        manager._router_pair = crop_spec.pair
        manager._active_engine = "PaddleOCR VL"
        spotting_spec = replace(crop_spec, pair=spotting_pair)

        with mock.patch.object(manager, "_router_finish") as finish, mock.patch.object(
            manager,
            "_router_runtime_spec",
            return_value=spotting_spec,
        ), mock.patch.object(
            manager,
            "_running_managed_container_names",
            return_value=[],
        ) as running_containers:
            manager._ensure_router_engine(
                "PaddleOCR VL Spotting",
                _RouterSettingsPage(),
                spotting_pair,
                resource_arbiter=None,
                runtime_service="paddleocr_vl_spotting",
                cancel_checker=None,
            )

        finish.assert_called_once_with(
            stop_container=True,
            resource_arbiter=None,
            runtime_service="paddleocr_vl",
            cancel_checker=None,
        )
        running_containers.assert_called_once_with("PaddleOCR VL Spotting")
        coordinator.load.assert_called_once()

    def test_custom_gemma_selection_terminally_finishes_a_stale_router_pair(self) -> None:
        spec = _spec()
        coordinator = mock.MagicMock()
        coordinator.snapshot.return_value = SimpleNamespace(pair=spec.pair.kind.value)
        manager = LocalGemmaRuntimeManager(router_coordinator=coordinator)
        manager._router_pair = spec.pair

        with mock.patch.object(
            manager,
            "_router_pair_for_server",
            return_value=None,
        ), mock.patch.object(
            manager,
            "_ensure_server_uncached",
        ):
            manager.ensure_server(
                _RouterSettingsPage(gemma_endpoint="http://localhost:18080/v1"),
                runtime_service="gemma",
            )

        coordinator.finish.assert_called_once_with(
            arbiter=None,
            service="gemma",
            stop_container=True,
            cancel_checker=None,
        )
        self.assertIsNone(manager._router_pair)

    def test_custom_gemma_cleanup_uses_the_loaded_ocr_owner_service(self) -> None:
        spec = _spec()
        coordinator = mock.MagicMock()
        coordinator.snapshot.return_value = SimpleNamespace(
            pair=spec.pair.kind.value,
            loaded_model=spec.ocr_model.alias,
        )
        manager = LocalGemmaRuntimeManager(router_coordinator=coordinator)
        manager._router_pair = spec.pair

        manager._finish_router_for_selection_change(
            resource_arbiter=None,
            runtime_service="gemma",
            cancel_checker=None,
        )

        coordinator.finish.assert_called_once_with(
            arbiter=None,
            service="paddleocr_vl",
            stop_container=True,
            cancel_checker=None,
        )

    def test_ocr_router_cancellation_reaches_the_stage_unchanged(self) -> None:
        spec = _spec()
        coordinator = mock.MagicMock()
        coordinator.load.side_effect = OperationCancelledError("cancelled")
        manager = LocalOCRRuntimeManager(router_coordinator=coordinator)

        with mock.patch.object(
            manager,
            "router_pair_for_engine",
            return_value=spec.pair,
        ), mock.patch.object(
            manager,
            "_router_runtime_spec",
            return_value=spec,
        ), mock.patch.object(
            manager,
            "_release_separate_server_for_router",
        ):
            with self.assertRaisesRegex(OperationCancelledError, "cancelled"):
                manager.ensure_engine(
                    "PaddleOCR VL",
                    _RouterSettingsPage(),
                    runtime_service="paddleocr_vl",
                )

        self.assertIsNone(manager._router_pair)
        coordinator.load.assert_called_once()

    def test_gemma_router_cancellation_reaches_the_stage_unchanged(self) -> None:
        spec = _spec()
        coordinator = mock.MagicMock()
        coordinator.current_pair_for_gemma.return_value = spec.pair
        coordinator.load.side_effect = OperationCancelledError("cancelled")
        manager = LocalGemmaRuntimeManager(router_coordinator=coordinator)
        manager.set_router_spec(spec)

        with self.assertRaisesRegex(OperationCancelledError, "cancelled"):
            manager.ensure_server(
                _RouterSettingsPage(),
                runtime_service="gemma",
            )

        self.assertIsNone(manager._router_pair)
        coordinator.load.assert_called_once()


class RouterStopBoundaryTests(unittest.TestCase):
    """Exercise real ownership, terminal capture and release across mocked I/O."""

    def setUp(self) -> None:
        self.spec = _spec()
        self.adapter = DockerRouterCommandAdapter(request_session=mock.Mock())
        self.contract, self.exited, self.running = LocalLlamaRouterContractTests._stopped_reuse_fixture(
            self.adapter, self.spec,
        )
        self.current = self.running
        self.stops = []
        self.docker = self.enterContext(mock.patch(
            "modules.utils.local_llama_router.adapter.run_docker_command", side_effect=self._docker,
        ))
        self.enterContext(mock.patch.object(
            self.adapter, "_inspect_container", side_effect=lambda _ref: self.current,
        ))
        self.occupants = self.enterContext(mock.patch.object(
            self.adapter, "_containers_publishing_port", return_value=(),
        ))
        self.port_available = self.enterContext(mock.patch.object(self.adapter, "_assert_host_port_available"))

    def _docker(self, command, **_kwargs):
        if command[1] == "stop":
            self.stops.append(command[-1])
            self.current = replace(self.current, running=False, status="exited", pid=None, ports={})
        else:
            self.assertEqual(command[1], "ps")
        return SimpleNamespace(returncode=0, stdout="")

    def test_port_discovery_pins_full_id_and_actual_loopback_binding(self) -> None:
        self.occupants.side_effect = lambda port: DockerRouterCommandAdapter._containers_publishing_port(
            self.adapter, port,
        )

        def discover(command, **kwargs):
            if command[1] != "ps":
                return self._docker(command, **kwargs)
            if f"publish={self.spec.pair.ocr_port}" not in command:
                return SimpleNamespace(returncode=0, stdout="")
            fmt = command[command.index("--format") + 1]
            identifier = self.running.container_id if "--no-trunc" in command else self.running.container_id[:12]
            listing = fmt.replace("{{.ID}}", identifier).replace("{{.Names}}", self.running.name)
            return SimpleNamespace(returncode=0, stdout=listing)

        self.docker.side_effect = discover
        for case, target in (
            ("same name", replace(self.running, container_id="2" * 64)),
            ("unpublished replacement", replace(self.running, container_id="2" * 64, ports={})),
            ("wrong port", replace(self.running, ports={"8080/tcp": [
                {"HostIp": "127.0.0.1", "HostPort": str(self.spec.pair.gemma_port)},
            ]})),
            ("wrong interface", replace(self.running, ports={"8080/tcp": [
                {"HostIp": "0.0.0.0", "HostPort": str(self.spec.pair.ocr_port)},
            ]})),
        ):
            with self.subTest(case=case):
                self.current = target
                self.stops.clear()
                with self.assertRaises(RouterAdapterOwnershipError):
                    self.adapter.stop_owned_pair_ports(self.spec.pair)
                self.assertEqual(self.stops, [])
        self.current = self.running
        self.stops.clear()
        self.assertEqual(self.adapter.stop_owned_pair_ports(self.spec.pair), (self.running.name,))
        self.assertEqual(self.stops, [self.running.container_id])

    def test_prepare_rejects_drift_before_stop_or_recreate(self) -> None:
        def docker(command, **kwargs):
            if command[1] == "ps":
                return SimpleNamespace(returncode=0, stdout=self.running.container_id)
            return self._docker(command, **kwargs)

        self.docker.side_effect = docker
        changed = replace(self.running, started_at="another-start", pid=101)
        for stage, target in (
            ("before stop", changed),
            ("before compose", changed),
            ("before compose", replace(self.running, pid=101)),
            ("before compose", replace(self.exited, started_at="another-start")),
        ):
            with self.subTest(stage=stage, target=target.started_at), mock.patch.object(
                self.adapter, "_run_compose", side_effect=RouterAdapterError("unexpected recreate"),
            ) as compose:
                self.current = self.running
                self.stops.clear()

                def discover(_port):
                    if stage == "before stop":
                        self.current = target
                    return (self.current,)

                self.occupants.side_effect = discover
                self.port_available.side_effect = lambda *_args, **_kwargs: setattr(self, "current", target)
                with self.assertRaises(RouterAdapterOwnershipError):
                    self.adapter.prepare(self.contract, on_start=mock.Mock())
                compose.assert_not_called()
                self.assertEqual(self.stops, [] if stage == "before stop" else [self.running.container_id])

    def test_container_malformed_pid_never_enables_empty_worker_fallback(self) -> None:
        valid = "31, GPU-router-test, worker, [N/A]\n"
        for output in ("N/A, GPU-router-test, worker, 1", valid + "N/A, GPU-router-test, worker, 1",
                       valid + "32, GPU-router-test", "0, GPU-router-test, worker, 1"):
            with self.subTest(output=output), mock.patch.object(
                self.adapter, "_router_worker_processes", return_value={"query_available": True, "rows": []},
            ) as fallback, mock.patch.object(
                self.adapter, "_container_process_ids", return_value=frozenset({31}),
            ):
                self.docker.side_effect = [
                    SimpleNamespace(returncode=0, stdout="0, GPU-router-test, RTX, 12282, 200, 12082, 0, 0"),
                    SimpleNamespace(returncode=0, stdout=output),
                ]
                evidence = self.adapter.terminal_gpu_evidence(self.contract)
                self.assertFalse(evidence.process_evidence_available)
                fallback.assert_not_called()

    def test_empty_driver_table_requires_a_complete_worker_listing(self) -> None:
        with mock.patch.object(self.adapter, "_container_process_ids", return_value=frozenset({1})):
            for listing, available in (("1 router", True), ("1 router\nN/A worker", False), ("1 router\n32", False)):
                with self.subTest(listing=listing):
                    self.docker.side_effect = [
                        SimpleNamespace(returncode=0, stdout="0, GPU-router-test, RTX, 12282, 200, 12082, 0, 0"),
                        SimpleNamespace(returncode=0, stdout=""),
                        SimpleNamespace(returncode=0, stdout=listing),
                    ]
                    evidence = self.adapter.terminal_gpu_evidence(self.contract)
                    self.assertEqual(evidence.process_evidence_available, available)
                    self.assertEqual(evidence.internal_process_ids, frozenset())

    def test_port_cleanup_requires_consistent_name_and_fingerprint(self) -> None:
        labels = dict(self.running.labels)
        del labels[ROUTER_FINGERPRINT_LABEL]
        for case, occupant in (
            ("missing fingerprint", replace(self.running, labels=labels)),
            ("wrong name", replace(self.running, name="foreign")),
            ("both", replace(self.running, name="foreign", labels=labels)),
            ("invalid fingerprint", replace(self.running, labels={**labels, ROUTER_FINGERPRINT_LABEL: "?"})),
        ):
            for strict in (True, False):
                with self.subTest(case=case, strict=strict):
                    self.current = occupant
                    self.occupants.return_value = (occupant,)
                    self.stops.clear()
                    rejected = False
                    try:
                        released = self.adapter.stop_owned_pair_ports(
                            self.spec.pair, reject_foreign=strict, require_ports_free=False,
                        )
                    except RouterAdapterOwnershipError:
                        rejected = True
                    self.assertEqual(self.stops, [])
                    self.assertEqual(rejected, strict)
                    if not rejected:
                        self.assertEqual(released, ())

    def test_port_cleanup_rechecks_lifetime_after_discovery(self) -> None:
        self.occupants.return_value = (self.running,)
        self.current = replace(self.running, started_at="another-start", pid=101)
        try:
            self.adapter.stop_owned_pair_ports(self.spec.pair)
        except RouterAdapterOwnershipError:
            pass
        self.assertEqual(self.stops, [])

    def test_port_cleanup_stops_previous_valid_fingerprint_once_and_skips_exited(self) -> None:
        previous = _contract(replace(
            self.spec, ocr_model=replace(self.spec.ocr_model, source_fingerprint="older"),
        ))
        self.assertNotEqual(previous.fingerprint, self.contract.fingerprint)
        self.current = replace(self.running, labels=previous.ownership_labels)
        self.occupants.return_value = (self.current,)
        self.assertEqual(self.adapter.stop_owned_pair_ports(self.spec.pair), (self.running.name,))
        self.occupants.return_value = (self.current,)
        self.assertEqual(self.adapter.stop_owned_pair_ports(self.spec.pair), ())
        self.assertEqual(self.stops, [self.running.container_id])

    def test_cancel_before_port_stop_preserves_owner(self) -> None:
        self.occupants.return_value = (self.running,)
        with self.assertRaises(OperationCancelledError):
            self.adapter.stop_owned_pair_ports(self.spec.pair, cancel_checker=lambda: True)
        self.assertEqual(self.stops, [])

    def _new_coordinator(self, *after):
        def compose_up(*_args, **_kwargs):
            self.current = self.running

        self.current = replace(self.exited, exists=False, container_id="")
        self.enterContext(mock.patch.object(self.adapter, "build_contract", return_value=self.contract))
        self.enterContext(mock.patch.object(self.adapter, "_run_compose", side_effect=compose_up))
        self.enterContext(mock.patch.object(self.adapter, "_wait_for_health"))
        self.enterContext(mock.patch.object(
            self.adapter, "model_snapshot", return_value=RouterModelSnapshot((), 0, True, (), {}, {}),
        ))
        self.enterContext(mock.patch.dict(os.environ, {
            "WSL_INTEROP": "synthetic", GPU_RELEASE_ENFORCEMENT_ENV: "1",
        }))
        self.pids = self.enterContext(mock.patch.object(
            self.adapter, "_container_process_ids", return_value=frozenset({1}),
        ))
        self.gpu = self.enterContext(mock.patch.object(
            self.adapter, "gpu_snapshot", return_value=_gpu_snapshot(200, set(), router_worker_ids=set()),
        ))
        return LocalLlamaRouterCoordinator(
            adapter=self.adapter, router_release_timeout_sec=0,
            gpu_sampler=_SequenceSampler([_gpu_snapshot(100, {7}), _gpu_snapshot(200, {7}), *after]),
        )

    def _prepare(self, *after):
        coordinator = self._new_coordinator(*after)
        coordinator.prepare(self.spec, service="ocr")
        return coordinator

    def _assert_release_blocks_load(self, coordinator):
        self.assertEqual(coordinator.snapshot().state, RouterState.RELEASE_FAILED)
        self.assertEqual(coordinator._fallback_arbiter.snapshot().active_model, "ocr")
        with self.assertRaises(RuntimeLeaseConflictError):
            coordinator.load(self.spec, self.spec.gemma_model.alias, service="gemma")

    def _load_ocr(self, coordinator):
        models = _FakeAdapter(self.contract)
        for method in ("model_snapshot", "load_model", "unload_model"):
            self.enterContext(mock.patch.object(self.adapter, method, side_effect=getattr(models, method)))
        self.enterContext(mock.patch.object(self.adapter, "owned_gpu_process_ids", return_value=frozenset({31})))
        self.pids.return_value = frozenset({31})
        samples = _SequenceSampler([_gpu_snapshot(100, set()), _gpu_snapshot(200, {31})])
        self.gpu.side_effect = lambda _contract: samples()
        coordinator.load(self.spec, self.spec.ocr_model.alias, service="ocr")

    def test_verified_port_stop_loss_cannot_release_the_lease_to_a_new_target(self) -> None:
        replacement = replace(self.running, container_id="2" * 64, started_at="new-start", pid=101)
        absent = replace(self.exited, exists=False, container_id="", labels={})

        def docker(command, **kwargs):
            if command[1] == "ps":
                return SimpleNamespace(returncode=0, stdout=self.current.container_id)
            result = self._docker(command, **kwargs)
            if case != "stopped":
                self.current = absent
            return result

        def compose(*_args, **_kwargs):
            self.current = replacement

        def inspect(ref):
            if self.stops and case == "inspect error" and not post_stop_reads:
                post_stop_reads.append(ref)
                raise RouterAdapterError("stop inspection failed")
            if self.stops:
                post_stop_reads.append(ref)
            return self.current

        self.docker.side_effect = docker
        self.occupants.side_effect = lambda _port: (self.current,) if self.current.running else ()
        for strict in ("", "1"):
            for case in ("missing", "inspect error", "stopped"):
                with self.subTest(strict=strict, case=case):
                    self.stops.clear()
                    post_stop_reads = []
                    coordinator = self._new_coordinator(_gpu_snapshot(100, {7}))
                    self.current = self.running
                    self.adapter._run_compose.side_effect = compose
                    with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}), mock.patch.object(
                        self.adapter, "_inspect_container", side_effect=inspect,
                    ), mock.patch.object(
                        self.adapter, "_request_json", side_effect=RouterAdapterError("unexpected POST"),
                    ) as post:
                        if case == "stopped":
                            coordinator.prepare(self.spec, service="ocr")
                            self.assertEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)
                            self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)
                            self.assertEqual(self.adapter._stop_target, replacement)
                            self.adapter._run_compose.assert_called_once()
                        else:
                            with self.assertRaises(RouterStateError) as raised:
                                coordinator.prepare(self.spec, service="ocr")
                            first = coordinator.snapshot()
                            with self.assertRaises(RuntimeLeaseConflictError):
                                coordinator.load(self.spec, self.spec.gemma_model.alias, service="gemma")
                            self.assertIsInstance(raised.exception, RouterReleaseError)
                            self.assertIn(str(raised.exception.__cause__), first.failure)
                            self.assertIsNone(first.release_evidence)
                            self.assertEqual(self.adapter._stop_target, self.running)
                            self.adapter._run_compose.assert_not_called()
                            if case == "missing":
                                self.assertEqual(post_stop_reads[:2], [self.running.container_id, self.running.name])
                            self.current = replacement
                            with self.assertRaises(RouterReleaseError):
                                coordinator.stop(service="ocr")
                            self.assertEqual(coordinator.snapshot().failure, first.failure)
                            self._assert_release_blocks_load(coordinator)
                        post.assert_not_called()
                        self.assertEqual(self.stops, [self.running.container_id])

    def test_last_load_pid_response_cannot_authorize_inference_on_a_changed_target(self) -> None:
        targets = {
            **self._changed_targets(),
            "name rebound": self.running,
            "inspect error": self.running,
            "unchanged": self.running,
        }
        alias = self.spec.ocr_model.alias
        for strict in ("", "1"):
            for case, target in targets.items():
                with self.subTest(strict=strict, case=case):
                    self.stops.clear()
                    coordinator = self._prepare()
                    self.adapter.model_snapshot.return_value = RouterModelSnapshot((alias,), 1, True, (), {}, {})
                    self.gpu.side_effect = [_gpu_snapshot(100, set()), _gpu_snapshot(200, {31})]
                    sampled = False
                    failed_lookup = False

                    def inspect(ref):
                        nonlocal failed_lookup
                        if sampled and case == "inspect error" and not failed_lookup:
                            failed_lookup = True
                            raise RouterAdapterError("final inspection failed")
                        if sampled and case == "name rebound" and ref == self.running.name:
                            return replace(self.running, container_id="2" * 64)
                        return self.current

                    def docker(command, **kwargs):
                        nonlocal sampled
                        if command[1] == "top":
                            return SimpleNamespace(returncode=0, stdout="PID")
                        if command[1] == "exec":
                            self.assertEqual(command[2:], [self.running.container_id, "ps", "-eo", "pid"])
                            sampled = True
                            self.current = target
                            return SimpleNamespace(returncode=0, stdout="PID\n31")
                        return self._docker(command, **kwargs)

                    with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}), mock.patch.object(
                        self.adapter, "_inspect_container", side_effect=inspect,
                    ), mock.patch.object(self.adapter, "_request_json") as post, mock.patch(
                        "modules.utils.local_llama_router.adapter.run_docker_command", side_effect=docker,
                    ):
                        if case == "unchanged":
                            coordinator.load(self.spec, alias, service="ocr")
                        else:
                            with self.assertRaises(RouterReleaseError):
                                coordinator.load(self.spec, alias, service="ocr")
                        self.assertTrue(sampled)
                        current = coordinator.snapshot()
                        if case == "unchanged":
                            self.assertEqual(current.state, RouterState.OCR_LOADED)
                            with coordinator.inference_lease(pair=self.spec.pair, model_alias=alias) as granted:
                                self.assertEqual(granted, alias)
                        else:
                            with self.assertRaises(RouterStateError):
                                with coordinator.inference_lease(pair=self.spec.pair, model_alias=alias):
                                    self.fail(f"inference admitted in {current.state.value}")
                            self.assertFalse(current.accepting_requests)
                            self.assertIsNone(current.loaded_model)
                            self.assertEqual(current.model_generation, 0)
                            self.assertTrue(current.failure)
                            self._assert_release_blocks_load(coordinator)
                            if case == "inspect error":
                                self.assertIn("final inspection failed", current.failure)
                            else:
                                with self.assertRaises(RouterReleaseError):
                                    coordinator.stop(service="ocr")
                                self.assertEqual(coordinator.snapshot().failure, current.failure)
                                self._assert_release_blocks_load(coordinator)
                        post.assert_called_once()
                        self.assertEqual(post.call_args.args, ("POST", f"{self.spec.pair.router_base_url}/models/load"))
                        self.assertEqual(self.stops, [])

    def test_repeated_prepare_and_load_cannot_reuse_a_replaced_target(self) -> None:
        alias = self.spec.ocr_model.alias
        for loaded in (False, True):
            with self.subTest(loaded=loaded):
                coordinator = self._prepare()
                if loaded:
                    self._load_ocr(coordinator)
                self.current = replace(self.running, started_at="replacement")
                with mock.patch.object(self.adapter, "load_model") as load, self.assertRaises(RouterReleaseError):
                    if loaded:
                        coordinator.load(self.spec, alias, service="ocr")
                    else:
                        coordinator.prepare(self.spec, service="ocr")
                load.assert_not_called()
                self._assert_release_blocks_load(coordinator)
                with self.assertRaises(RouterStateError):
                    with coordinator.inference_lease(pair=self.spec.pair, model_alias=alias):
                        self.fail("replacement received an inference lease")
                self.assertEqual(self.stops, [])

    def _shared_stage(self):
        stage = object.__new__(StageBatchedProcessor)
        stage.main_page = SimpleNamespace(
            runtime_resource_arbiter=RuntimeResourceArbiter(), is_current_task_cancelled=lambda: False,
        )
        self.enterContext(mock.patch(
            "pipeline.stage_batched_processor.query_cuda_handoff_metrics", return_value=_gpu_snapshot(100, {7}),
        ))
        return stage, stage._runtime_resource_arbiter()

    def _shared_ocr(self, strict):
        def docker(command, **kwargs):
            if command[1] in {"top", "exec"}:
                return SimpleNamespace(returncode=0, stdout="PID\n31")
            return self._docker(command, **kwargs)

        self.stops.clear()
        stage, arbiter = self._shared_stage()
        coordinator = self._new_coordinator(_gpu_snapshot(100, {7}))
        self.enterContext(mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}))
        coordinator.prepare(self.spec, service="ocr", arbiter=arbiter)
        alias = self.spec.ocr_model.alias
        self.docker.side_effect = docker
        self.pids.return_value = frozenset({31})
        self.gpu.side_effect = [_gpu_snapshot(100, set()), _gpu_snapshot(200, {31}), _gpu_snapshot(200, {31})]
        self.adapter.model_snapshot.return_value = RouterModelSnapshot((alias,), 1, True, (), {}, {})
        post = self.enterContext(mock.patch.object(self.adapter, "_request_json"))
        coordinator.load(self.spec, alias, service="ocr", arbiter=arbiter)
        post.assert_called_once()
        post.reset_mock()
        self.assertEqual(arbiter.snapshot().active_model, "ocr")
        return coordinator, stage, arbiter, post

    def _assert_shared_ocr_blocked(self, coordinator, stage, arbiter, post, first):
        snapshot = arbiter.snapshot()
        fallback = mock.Mock()
        blocked = False
        try:
            stage._run_runtime_fallback(service="gemma", fallback=fallback)
        except RuntimeLeaseConflictError:
            blocked = True
        self.assertEqual(
            (snapshot.active_model, fallback.call_count, arbiter.snapshot().active_model, blocked),
            ("ocr", 0, "ocr", True),
            snapshot.states,
        )
        self.assertIn(snapshot.states["ocr"], {"model_ready", "release_failed"})
        self.assertEqual(coordinator.snapshot(), first)
        self.assertEqual(first.state, RouterState.RELEASE_FAILED)
        self.assertTrue(first.failure)
        self.assertFalse(first.accepting_requests)
        with self.assertRaises(RouterStateError):
            with coordinator.inference_lease(pair=self.spec.pair, model_alias=self.spec.ocr_model.alias):
                self.fail("unverified OCR admitted inference")
        post.assert_not_called()
        self.assertEqual(self.stops, [])

    def test_shared_ocr_retries_never_admit_gemma_after_ownership_loss(self) -> None:
        for strict in ("", "1"):
            for case, target in self._changed_targets().items():
                for retries in (0, 1, 3):
                    with self.subTest(strict=strict, case=case, retries=retries):
                        coordinator, stage, arbiter, post = self._shared_ocr(strict)
                        self.current = target
                        with self.assertRaises(RouterReleaseError):
                            coordinator.load(self.spec, self.spec.ocr_model.alias, service="ocr", arbiter=arbiter)
                        first = coordinator.snapshot()
                        for _ in range(retries):
                            with self.assertRaises((RouterReleaseError, RuntimeLeaseConflictError)):
                                coordinator.load(self.spec, self.spec.ocr_model.alias, service="ocr", arbiter=arbiter)
                        self._assert_shared_ocr_blocked(coordinator, stage, arbiter, post, first)
                        with self.assertRaises(RouterReleaseError):
                            coordinator.stop(service="ocr", arbiter=arbiter)
                        self.assertEqual(arbiter.snapshot().states["ocr"], "release_failed")
                        self._assert_shared_ocr_blocked(coordinator, stage, arbiter, post, first)

    def test_shared_ocr_retry_waiting_during_target_loss_retains_lease(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator, stage, arbiter, post = self._shared_ocr(strict)
                alias = self.spec.ocr_model.alias
                waiting = threading.Event()
                resume = threading.Event()

                def build(*_args, **_kwargs):
                    if not waiting.is_set():
                        waiting.set()
                        if not resume.wait(5):
                            raise TimeoutError("OCR retry did not resume")
                    return self.contract

                self.adapter.build_contract.side_effect = build
                with ThreadPoolExecutor(max_workers=1) as pool:
                    pending = pool.submit(coordinator.load, self.spec, alias, service="ocr", arbiter=arbiter)
                    try:
                        self.assertTrue(waiting.wait(5))
                        self.current = replace(self.running, started_at="new-start")
                        with self.assertRaises(RouterReleaseError):
                            coordinator.load(self.spec, alias, service="ocr", arbiter=arbiter)
                        first = coordinator.snapshot()
                    finally:
                        resume.set()
                    with self.assertRaises((RouterReleaseError, RuntimeLeaseConflictError)):
                        pending.result(timeout=5)
                self._assert_shared_ocr_blocked(coordinator, stage, arbiter, post, first)

    def test_shared_ocr_only_verified_stop_after_loss_allows_fallback(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator, stage, arbiter, post = self._shared_ocr(strict)
                self.current = self._changed_targets()["missing"]
                with self.assertRaises(RouterReleaseError):
                    coordinator.load(self.spec, self.spec.ocr_model.alias, service="ocr", arbiter=arbiter)
                first = coordinator.snapshot()
                with self.assertRaises(OperationCancelledError):
                    coordinator.load(
                        self.spec, self.spec.ocr_model.alias, service="ocr", arbiter=arbiter, cancel_checker=lambda: True,
                    )
                with self.assertRaises((RouterReleaseError, RuntimeLeaseConflictError)):
                    coordinator.load(self.spec, self.spec.ocr_model.alias, service="ocr", arbiter=arbiter)
                self._assert_shared_ocr_blocked(coordinator, stage, arbiter, post, first)
                self.current = self.running
                self.assertTrue(coordinator.finish(service="ocr", arbiter=arbiter, stop_container=True).verified)
                self.assertEqual(self.stops, [self.running.container_id])
                self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                self.assertIsNone(arbiter.snapshot().active_model)
                post.assert_not_called()
                fallback = mock.Mock()
                stage._run_runtime_fallback(service="gemma", fallback=fallback)
                fallback.assert_called_once_with()

    def test_shared_ocr_failure_before_acquisition_releases_temporary_lease(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator = self._new_coordinator()
                stage, arbiter = self._shared_stage()
                self.adapter.build_contract.side_effect = RouterAdapterError("preflight failed")
                with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}):
                    with self.assertRaisesRegex(RouterSetupError, "preflight failed"):
                        coordinator.load(self.spec, self.spec.ocr_model.alias, service="ocr", arbiter=arbiter)
                    self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                    self.assertIsNone(arbiter.snapshot().active_model)
                    self.assertEqual(arbiter.snapshot().states["ocr"], "stopped")
                    self.assertEqual(self.stops, [])
                    fallback = mock.Mock()
                    stage._run_runtime_fallback(service="gemma", fallback=fallback)
                    fallback.assert_called_once_with()

    _ocr_policy = {"primary_ocr_engine": "PaddleOCR VL"}

    def _nested_ocr_stage(self, strict, phase, target=None, *, mock_gemma=True):
        self.stops.clear()
        coordinator = self._new_coordinator(_gpu_snapshot(100, {7}))
        stage, arbiter = self._shared_stage()
        stage._prewarm_jobs = {}
        stage._prewarm_executor = None
        stage._performance_telemetry().resource_sampling_enabled = False
        ocr = LocalOCRRuntimeManager(router_coordinator=coordinator)
        gemma = LocalGemmaRuntimeManager(router_coordinator=coordinator)
        ocr.set_router_gemma_manager(gemma)
        stage.main_page.settings_page = _RouterSettingsPage()
        stage.main_page.local_ocr_runtime_manager = ocr
        stage.main_page.local_translation_runtime_manager = gemma
        self.enterContext(mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}))
        self.enterContext(mock.patch.object(ocr, "_running_managed_container_names", return_value=[]))
        self.enterContext(mock.patch.object(ocr, "_inspect_managed_container", return_value=None))
        self.enterContext(mock.patch.object(ocr, "_router_runtime_spec", return_value=self.spec))
        self.enterContext(mock.patch.object(gemma, "_stop_managed_container", return_value=False))
        if mock_gemma:
            self.enterContext(mock.patch.object(gemma, "ensure_server"))
        self.enterContext(mock.patch(
            "pipeline.stage_batched_processor.wait_for_global_vram_release",
            partial(wait_for_global_vram_release, sampler=lambda: _gpu_snapshot(100, {7})),
        ))
        post = self.enterContext(mock.patch.object(self.adapter, "_request_json"))
        idle = self.adapter.model_snapshot.return_value
        alias = self.spec.ocr_model.alias
        loaded = RouterModelSnapshot((alias,), 1, True, (), {}, {})

        def fail(*_args, **_kwargs):
            self.assertEqual(self.adapter._stop_target, self.running)
            if target is not None:
                self.current = target
            if phase == "cancel":
                raise OperationCancelledError("cancelled during health")
            raise RouterAdapterError(f"{phase} 503")

        def docker(command, **kwargs):
            if command[1] in {"top", "exec"}:
                if phase == "pid" and command[1] == "exec":
                    self.current = target
                return SimpleNamespace(returncode=0, stdout="PID\n31")
            return self._docker(command, **kwargs)

        self.docker.side_effect = docker
        self.pids.return_value = frozenset({31})
        self.gpu.side_effect = lambda _contract: _gpu_snapshot(200, {31}) if (
            self.gpu.call_count > 1 or phase in {"health", "models", "cancel"}
        ) else _gpu_snapshot(100, set())
        if phase in {"health", "cancel"}:
            self.adapter._wait_for_health.side_effect = fail
        self.adapter.model_snapshot.side_effect = fail if phase == "models" else lambda _pair: (
            loaded if post.called else idle
        )
        return coordinator, stage, arbiter, post

    def _assert_nested_ocr_blocked(self, coordinator, stage, arbiter, first):
        before = arbiter.snapshot()
        gemma = stage.main_page.local_translation_runtime_manager
        try:
            stage._await_gemma_runtime()
        except RuntimeLeaseConflictError:
            pass
        self.assertEqual(
            (before.active_model, before.states["paddleocr_vl"], gemma.ensure_server.call_count,
             arbiter.snapshot().active_model),
            ("paddleocr_vl", "release_failed", 0, "paddleocr_vl"),
        )
        self.assertEqual(coordinator.snapshot(), first)
        self.assertEqual(first.state, RouterState.RELEASE_FAILED)
        self.assertTrue(first.failure)
        self.assertFalse(first.accepting_requests)
        self.assertEqual(self.stops, [])
        with self.assertRaises(RouterStateError):
            with stage.main_page.local_ocr_runtime_manager.router_inference_lease(
                "PaddleOCR VL", stage.main_page.settings_page, resource_arbiter=arbiter,
            ):
                self.fail("failed OCR startup admitted inference")

    def test_nested_ocr_acquired_loss_retains_shared_lease_across_retries(self) -> None:
        targets = {**self._changed_targets(), "name": replace(self.running, name="other")}
        for strict in ("", "1"):
            for phase in ("health", "models", "pid"):
                for case, target in targets.items():
                    for retries in (0, 1, 3):
                        with self.subTest(strict=strict, phase=phase, case=case, retries=retries):
                            coordinator, stage, arbiter, post = self._nested_ocr_stage(strict, phase, target)
                            with self.assertRaises((LocalServiceSetupError, RouterReleaseError)):
                                stage._await_ocr_runtime(self._ocr_policy)
                            first = coordinator.snapshot()
                            if phase != "pid":
                                self.assertIn(f"{phase} 503", first.failure)
                            else:
                                self.assertIn("changed", first.failure)
                            for _ in range(retries):
                                with self.assertRaises((RuntimeLeaseConflictError, LocalServiceSetupError, RouterReleaseError)):
                                    stage._await_ocr_runtime(self._ocr_policy)
                            self.assertEqual(post.call_count, int(phase == "pid"))
                            self._assert_nested_ocr_blocked(coordinator, stage, arbiter, first)

    def test_nested_ocr_prewarm_loss_survives_shutdown_and_generation_reset(self) -> None:
        for strict in ("", "1"):
            for phase in ("health", "models"):
                for case in ("missing", "id", "pid", "start"):
                    for keep in (False, True):
                        with self.subTest(strict=strict, phase=phase, case=case, keep=keep):
                            coordinator, stage, arbiter, post = self._nested_ocr_stage(
                                strict, phase, self._changed_targets()[case],
                            )
                            try:
                                stage._start_ocr_container_prewarm(self._ocr_policy)
                                stage._await_ocr_container_prewarm()
                            finally:
                                stage._shutdown_prewarm_executor()
                            first = coordinator.snapshot()
                            self.assertIn(f"{phase} 503", first.failure)
                            self.assertEqual(arbiter.snapshot().states["paddleocr_vl"], "release_failed")
                            failed = False
                            try:
                                stage._shutdown_managed_runtimes(
                                    ocr_service="paddleocr_vl", preserve_sleeping_paddle=keep, raise_on_failure=True,
                                )
                            except RouterReleaseError:
                                failed = True
                            arbiter.reset()
                            post.assert_not_called()
                            self._assert_nested_ocr_blocked(coordinator, stage, arbiter, first)
                            self.assertTrue(failed)

    def test_nested_ocr_reuse_loss_and_explicit_verified_return(self) -> None:
        for strict in ("", "1"):
            for phase in ("reuse", "health"):
                with self.subTest(strict=strict, phase=phase):
                    missing = self._changed_targets()["missing"]
                    coordinator, stage, arbiter, post = self._nested_ocr_stage(strict, phase, missing)
                    if phase == "reuse":
                        stage._await_ocr_runtime(self._ocr_policy)
                        stage._await_ocr_runtime(self._ocr_policy)
                        self.assertEqual(coordinator.snapshot().state, RouterState.OCR_LOADED)
                        post.assert_called_once()
                        post.reset_mock()
                        self.current = missing
                    with self.assertRaises((LocalServiceSetupError, RouterReleaseError)):
                        stage._await_ocr_runtime(self._ocr_policy)
                    first = coordinator.snapshot()
                    self._assert_nested_ocr_blocked(coordinator, stage, arbiter, first)
                    self.current = self.running
                    coordinator._gpu_sampler = _SequenceSampler([_gpu_snapshot(200, {7}), _gpu_snapshot(100, {7})])
                    stage._shutdown_managed_runtimes(ocr_service="paddleocr_vl", raise_on_failure=True)
                    self.assertTrue(coordinator.snapshot().release_evidence.verified)
                    self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                    self.assertIsNone(arbiter.snapshot().active_model)
                    self.assertEqual(self.stops, [self.running.container_id])
                    post.assert_not_called()
                    stage._await_gemma_runtime()
                    stage.main_page.local_translation_runtime_manager.ensure_server.assert_called_once()

    def test_nested_ocr_outer_cleanup_cannot_retry_a_transient_loss(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator, stage, _, post = self._nested_ocr_stage(
                    strict, "health", self._changed_targets()["missing"],
                )
                transitions = []

                def restore(service, state, _previous, _outcome):
                    if service == "paddleocr_vl":
                        transitions.append(state.value)
                        if state.value == "release_failed":
                            self.current = self.running

                arbiter = RuntimeResourceArbiter(transition_callback=restore)
                stage.main_page.runtime_resource_arbiter = arbiter
                with self.assertRaisesRegex(RouterReleaseError, "health 503") as caught:
                    stage._await_ocr_runtime(self._ocr_policy)
                self.assertIsInstance(caught.exception.__cause__, LocalServiceSetupError)
                self.assertEqual(self.current, self.running)
                self.assertNotIn("stopped", transitions)
                self.assertNotIn("releasing", transitions)
                post.assert_not_called()
                self._assert_nested_ocr_blocked(coordinator, stage, arbiter, coordinator.snapshot())

    def test_nested_ocr_prewarm_preflight_does_not_reserve_a_failed_pair(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator, stage, arbiter, post = self._nested_ocr_stage(strict, "preflight")
                self.adapter.build_contract.side_effect = RouterAdapterError("preflight failed")
                try:
                    stage._start_ocr_container_prewarm(self._ocr_policy)
                    stage._await_ocr_container_prewarm()
                finally:
                    stage._shutdown_prewarm_executor()
                self.adapter.build_contract.assert_called_once()
                self.assertFalse(stage.main_page.local_ocr_runtime_manager.router_is_active())
                self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                self.assertIsNone(arbiter.snapshot().active_model)
                stage._shutdown_managed_runtimes(ocr_service="paddleocr_vl", raise_on_failure=True)
                arbiter.reset()
                stage._await_gemma_runtime()
                stage.main_page.local_translation_runtime_manager.ensure_server.assert_called_once()
                post.assert_not_called()
                self.assertEqual(self.stops, [])

    def test_nested_ocr_preflight_failure_and_inflight_cancel_have_distinct_outcomes(self) -> None:
        for strict in ("", "1"):
            for phase in ("preflight", "cancel", "lost_cancel"):
                with self.subTest(strict=strict, phase=phase):
                    lost = phase == "lost_cancel"
                    coordinator, stage, arbiter, post = self._nested_ocr_stage(
                        strict, "cancel", self._changed_targets()["missing"] if lost else None,
                    )
                    if phase == "preflight":
                        self.adapter.build_contract.side_effect = RouterAdapterError("preflight failed")
                        with self.assertRaisesRegex(LocalServiceSetupError, "preflight failed"):
                            stage._await_ocr_runtime(self._ocr_policy)
                    elif lost:
                        with self.assertRaises((LocalServiceSetupError, RouterReleaseError)):
                            stage._await_ocr_runtime(self._ocr_policy)
                        first = coordinator.snapshot()
                        self.assertIn("OperationCancelledError: cancelled during health", first.failure)
                        self._assert_nested_ocr_blocked(coordinator, stage, arbiter, first)
                    else:
                        with self.assertRaisesRegex(OperationCancelledError, "cancelled during health"):
                            stage._await_ocr_runtime(self._ocr_policy)
                        self.assertTrue(coordinator.snapshot().release_evidence.verified)
                    post.assert_not_called()
                    if not lost:
                        self.assertEqual(self.stops, [self.running.container_id] if phase == "cancel" else [])
                        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                        self.assertIsNone(arbiter.snapshot().active_model)
                        stage._await_gemma_runtime()
                        stage.main_page.local_translation_runtime_manager.ensure_server.assert_called_once()

    def test_nested_ocr_queued_reentry_cannot_release_failed_start(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator, stage, arbiter, post = self._nested_ocr_stage(
                    strict, "health", self._changed_targets()["missing"],
                )
                fail = self.adapter._wait_for_health.side_effect
                acquired = threading.Event()
                queued = threading.Event()

                def pause(*args, **kwargs):
                    acquired.set()
                    if not queued.wait(5):
                        raise TimeoutError("second OCR request did not enter")
                    fail(*args, **kwargs)

                self.adapter._wait_for_health.side_effect = pause
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(stage._await_ocr_runtime, self._ocr_policy)
                    self.assertTrue(acquired.wait(5))
                    stage.main_page.is_current_task_cancelled = lambda: queued.set() or False
                    second = pool.submit(stage._await_ocr_runtime, self._ocr_policy)
                    with self.assertRaises((LocalServiceSetupError, RouterReleaseError)):
                        first.result(timeout=5)
                    failed = coordinator.snapshot()
                    self.assertIn("health 503", failed.failure)
                    with self.assertRaises((RuntimeLeaseConflictError, LocalServiceSetupError, RouterReleaseError)):
                        second.result(timeout=5)
                post.assert_not_called()
                self._assert_nested_ocr_blocked(coordinator, stage, arbiter, failed)

    def test_nested_ocr_never_claims_a_foreign_service(self) -> None:
        coordinator, stage, arbiter, post = self._nested_ocr_stage("1", "health")
        with arbiter.model_start(arbiter.token("other")):
            pass
        with self.assertRaises(RuntimeLeaseConflictError):
            stage._await_ocr_runtime(self._ocr_policy)
        manager = stage.main_page.local_ocr_runtime_manager
        with self.assertRaises(LocalServiceSetupError):
            manager.ensure_engine(
                "PaddleOCR VL", stage.main_page.settings_page, resource_arbiter=arbiter, runtime_service="paddleocr_vl",
            )
        self.assertFalse(manager.router_is_active())
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertEqual(arbiter.snapshot().active_model, "other")
        self.assertEqual(arbiter.snapshot().states, {"other": "model_ready"})
        self.adapter._run_compose.assert_not_called()
        post.assert_not_called()
        self.assertEqual(self.stops, [])

    def _gemma_handoff(self, strict, *, transition_callback=None):
        coordinator, stage, arbiter, post = self._nested_ocr_stage(strict, "handoff", mock_gemma=False)
        if transition_callback is not None:
            arbiter = RuntimeResourceArbiter(transition_callback=transition_callback)
            stage.main_page.runtime_resource_arbiter = arbiter
        stage.inpainting = mock.Mock()
        self.enterContext(mock.patch("pipeline.stage_batched_processor.get_inpainter_runtime", return_value={
            "device": "cuda",
        }))
        gemma = stage.main_page.local_translation_runtime_manager
        self.enterContext(mock.patch.object(
            gemma, "_load_runtime_contract", side_effect=AssertionError("unexpected standalone startup"),
        ))
        resident = ()

        def request(method, url, *, json_payload, **_kwargs):
            nonlocal resident
            self.assertEqual(method, "POST")
            self.assertEqual(self.current, self.running)
            resident = (json_payload["model"],) if url.endswith("/load") else ()

        post.side_effect = request
        self.adapter.model_snapshot.side_effect = lambda _pair, *, include_slots=True: RouterModelSnapshot(
            resident, len(resident), True, (), {}, {},
        )
        self.gpu.side_effect = lambda _contract: (
            _gpu_snapshot(200, {31}) if resident else _gpu_snapshot(100, set())
        )
        stage._await_ocr_runtime(self._ocr_policy)
        self.assertEqual(arbiter.snapshot().active_model, "paddleocr_vl")
        stage._shutdown_runtime_with_retry(
            "OCR", stage.main_page.local_ocr_runtime_manager, context="OCR to Gemma",
            raise_on_failure=True, release_for_handoff=True, service="paddleocr_vl",
        )
        self.assertEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)
        self.assertTrue(coordinator.snapshot().release_evidence.verified)
        self.assertIsNone(arbiter.snapshot().active_model)
        self.assertEqual(post.call_count, 2)
        post.reset_mock()
        return coordinator, stage, arbiter, post

    def _request_inpainter(self, stage):
        # This is a separate request after the failed prewarm, not an automatic fallback.
        try:
            stage._ensure_inpainter()
        except RuntimeLeaseConflictError:
            return False
        stage._release_inpainter_runtime_lease(release_succeeded=True)
        return True

    def _assert_gemma_retained(self, coordinator, stage, arbiter, first):
        manager = stage.main_page.local_translation_runtime_manager
        lease = arbiter.snapshot()
        inferred = False
        try:
            with manager.router_inference_lease(stage.main_page.settings_page):
                inferred = True
        except (RouterStateError, LocalServiceSetupError):
            pass
        admitted = self._request_inpainter(stage)
        self.assertEqual(
            (lease.active_model, lease.states["gemma"], inferred, admitted, stage.inpainting._ensure_inpainter.call_count),
            ("gemma", "release_failed", False, False, 0),
        )
        self.assertEqual(coordinator.snapshot(), first)
        self.assertEqual(first.state, RouterState.RELEASE_FAILED)
        self.assertTrue(first.failure)
        self.assertFalse(first.accepting_requests)
        self.assertEqual(self.stops, [])
        manager._load_runtime_contract.assert_not_called()

    def test_gemma_handoff_loss_blocks_separate_inpainter_request_and_retries(self) -> None:
        targets = {**self._changed_targets(), "name": replace(self.running, name="other")}
        errors = (LocalServiceSetupError, RouterReleaseError, RuntimeLeaseConflictError)
        for strict in ("", "1"):
            for phase in ("ready", "pid"):
                for case, target in targets.items():
                    with self.subTest(strict=strict, phase=phase, case=case):
                        coordinator, stage, arbiter, post = self._gemma_handoff(strict)
                        original = self.docker.side_effect

                        def docker(command, **kwargs):
                            result = original(command, **kwargs)
                            if command[1] == "exec":
                                self.current = target
                            return result

                        if phase == "ready":
                            self.current = target
                        else:
                            self.docker.side_effect = docker
                        with ThreadPoolExecutor(max_workers=1) as stage._prewarm_executor:
                            stage._start_gemma_prewarm()
                            with self.assertRaises(errors):
                                stage._prewarm_jobs["gemma"].result(timeout=5)
                            first = coordinator.snapshot()
                            with self.assertRaises(errors):
                                stage._await_gemma_runtime()
                        self.assertIn("changed", first.failure)
                        self.assertEqual(post.call_count, int(phase == "pid"))
                        self._assert_gemma_retained(coordinator, stage, arbiter, first)
                        with self.assertRaises(LocalServiceSetupError):
                            stage.main_page.local_translation_runtime_manager.ensure_server(
                                stage.main_page.settings_page, resource_arbiter=arbiter, runtime_service="gemma",
                            )
                        for _ in range(3):
                            with self.assertRaises(RuntimeLeaseConflictError):
                                stage._await_gemma_runtime()
                        stage._shutdown_prewarm_executor()
                        with self.assertRaises(RouterReleaseError):
                            stage._shutdown_managed_runtimes(ocr_service="paddleocr_vl", raise_on_failure=True)
                        arbiter.reset()
                        self._assert_gemma_retained(coordinator, stage, arbiter, first)
                        self.assertEqual(post.call_count, int(phase == "pid"))

    def test_gemma_handoff_verified_stop_allows_next_generation(self) -> None:
        for strict in ("", "1"):
            for lost in (False, True):
                with self.subTest(strict=strict, lost=lost):
                    coordinator, stage, arbiter, post = self._gemma_handoff(strict)
                    gemma = stage.main_page.local_translation_runtime_manager
                    with ThreadPoolExecutor(max_workers=1) as stage._prewarm_executor:
                        stage._start_gemma_prewarm()
                        stage._await_gemma_runtime()
                    post.assert_called_once()
                    self.assertEqual(arbiter.snapshot().active_model, "gemma")
                    self.assertFalse(self._request_inpainter(stage))
                    with gemma.router_inference_lease(stage.main_page.settings_page) as alias:
                        self.assertEqual(alias, DEFAULT_GEMMA_ROUTER_MODEL)
                    if lost:
                        self.current = self._changed_targets()["missing"]
                        with self.assertRaises(RouterReleaseError):
                            stage._await_gemma_runtime()
                        self._assert_gemma_retained(coordinator, stage, arbiter, coordinator.snapshot())
                        self.current = self.running
                    stage._shutdown_prewarm_executor()
                    stage._shutdown_managed_runtimes(ocr_service="paddleocr_vl", raise_on_failure=True)
                    self.assertEqual(self.stops, [self.running.container_id])
                    self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                    self.assertTrue(coordinator.snapshot().release_evidence.verified)
                    self.assertIsNone(arbiter.snapshot().active_model)
                    self.assertEqual(post.call_count, 1 if lost else 2)
                    arbiter.reset()
                    self.assertTrue(self._request_inpainter(stage))
                    stage.inpainting._ensure_inpainter.assert_called_once()

    def test_gemma_handoff_cancel_before_or_during_load_and_foreign_owner(self) -> None:
        for strict in ("", "1"):
            for phase in ("foreign", "before", "during", "lost"):
                with self.subTest(strict=strict, phase=phase):
                    coordinator, stage, arbiter, post = self._gemma_handoff(strict)
                    gemma = stage.main_page.local_translation_runtime_manager
                    if phase == "foreign":
                        with arbiter.model_start(arbiter.token("other")):
                            pass
                        with self.assertRaises(RuntimeLeaseConflictError):
                            stage._await_gemma_runtime()
                        self.assertEqual(arbiter.snapshot().active_model, "other")
                        self.assertFalse(gemma.router_is_active())
                        self.assertEqual(self.stops, [])
                        post.assert_not_called()
                        continue
                    if phase == "before":
                        stage.main_page.is_current_task_cancelled = lambda: True
                        with self.assertRaises(OperationCancelledError):
                            stage._await_gemma_runtime()
                        self.assertEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)
                        self.assertIsNone(arbiter.snapshot().active_model)
                        self.assertFalse(gemma.router_is_active())
                        post.assert_not_called()
                        continue
                    send = post.side_effect

                    def cancel(*args, **kwargs):
                        send(*args, **kwargs)
                        if phase == "lost":
                            self.current = self._changed_targets()["missing"]
                        raise OperationCancelledError("Gemma load cancelled")

                    post.side_effect = cancel
                    if phase == "lost":
                        with self.assertRaises((LocalServiceSetupError, RouterReleaseError)):
                            stage._await_gemma_runtime()
                        first = coordinator.snapshot()
                        self.assertIn("OperationCancelledError: Gemma load cancelled", first.failure)
                        self._assert_gemma_retained(coordinator, stage, arbiter, first)
                    else:
                        with self.assertRaisesRegex(OperationCancelledError, "Gemma load cancelled"):
                            stage._await_gemma_runtime()
                        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                        self.assertTrue(coordinator.snapshot().release_evidence.verified)
                        self.assertIsNone(arbiter.snapshot().active_model)
                    post.assert_called_once()

    def test_gemma_handoff_transient_loss_does_not_admit_queued_inpainter(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                requested = threading.Event()
                entered = threading.Event()

                def restore(service, state, _previous, _outcome):
                    if service == "gemma" and state.value == "release_failed":
                        self.current = self.running

                coordinator, stage, arbiter, post = self._gemma_handoff(strict, transition_callback=restore)
                original = self.docker.side_effect

                def docker(command, **kwargs):
                    result = original(command, **kwargs)
                    if command[1] == "exec":
                        entered.set()
                        if not requested.wait(5):
                            raise TimeoutError("no queued request")
                        self.current = self._changed_targets()["missing"]
                    return result

                def request():
                    requested.set()
                    return self._request_inpainter(stage)

                self.docker.side_effect = docker
                with ThreadPoolExecutor(max_workers=2) as pool:
                    loading = pool.submit(stage._await_gemma_runtime)
                    self.assertTrue(entered.wait(5))
                    queued = pool.submit(request)
                    with self.assertRaises((LocalServiceSetupError, RouterReleaseError)):
                        loading.result(timeout=5)
                    self.assertFalse(queued.result(timeout=5))
                self.assertEqual(self.current, self.running)
                first = coordinator.snapshot()
                self._assert_gemma_retained(coordinator, stage, arbiter, first)
                post.assert_called_once()
                stage._shutdown_managed_runtimes(ocr_service="paddleocr_vl", raise_on_failure=True)
                self.assertTrue(coordinator.snapshot().release_evidence.verified)
                self.assertIsNone(arbiter.snapshot().active_model)
                self.assertEqual(self.stops, [self.running.container_id])

    def test_acquired_startup_loss_before_readiness_retains_lease_and_cause(self) -> None:
        def start(command, **kwargs):
            if command[1] == "start":
                self.current = self.running
            elif command[1] != "ps":
                return self._docker(command, **kwargs)
            return SimpleNamespace(returncode=0, stdout=self.current.container_id)

        self.docker.side_effect = start
        for strict in ("", "1"):
            for reuse in (False, True):
                for phase in ("_wait_for_health", "model_snapshot"):
                    with self.subTest(strict=strict, reuse=reuse, phase=phase):
                        coordinator = self._new_coordinator(_gpu_snapshot(100, {7}))
                        if reuse:
                            self.current = self.exited
                        error = RouterAdapterError(f"{phase} 503")

                        def lose_target(*_args, **_kwargs):
                            self.assertEqual(self.adapter._stop_target, self.running)
                            self.current = replace(self.exited, exists=False, container_id="", labels={})
                            raise error

                        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}), mock.patch.object(
                            self.adapter, phase, side_effect=lose_target,
                        ), mock.patch.object(self.adapter, "load_model") as load:
                            with self.assertRaises(RouterReleaseError) as raised:
                                coordinator.prepare(self.spec, service="ocr")
                            self.assertIs(raised.exception.__cause__, error)
                            with self.assertRaises(RouterReleaseError):
                                coordinator.stop(service="ocr")
                            self.assertIn("503", coordinator.snapshot().failure)
                            self.assertIsNone(coordinator.snapshot().release_evidence)
                            self._assert_release_blocks_load(coordinator)
                            load.assert_not_called()
                            self.assertEqual(self.stops, [])

    def test_successful_readiness_response_cannot_release_a_replaced_target(self) -> None:
        coordinator = self._new_coordinator()
        idle = self.adapter.model_snapshot.return_value

        def second_read(_pair):
            if self.adapter.model_snapshot.call_count == 2:
                self.current = replace(self.running, started_at="replacement")
            return idle

        self.adapter.model_snapshot.side_effect = second_read
        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}):
            with self.assertRaises(RouterReleaseError):
                coordinator.prepare(self.spec, service="ocr")
        self.assertEqual(self.stops, [])
        self._assert_release_blocks_load(coordinator)

    def _changed_targets(self):
        return {
            "missing": replace(self.exited, exists=False, container_id="", labels={}),
            "id": replace(self.running, container_id="2" * 64),
            "pid": replace(self.running, pid=101),
            "start": replace(self.running, started_at="new-start"),
            "published": replace(self.running, ports={}),
            "configured": replace(self.running, configured_ports={}),
            "labels": replace(self.running, labels={}),
        }

    def test_keep_requires_original_running_target_after_last_worker_sample(self) -> None:
        targets = {
            **self._changed_targets(),
            "rebound": self.running,
            "inspect error": self.running,
            "unchanged": self.running,
        }
        for strict in ("", "1"):
            for case, target in targets.items():
                with self.subTest(strict=strict, case=case):
                    coordinator = self._prepare()
                    self._load_ocr(coordinator)
                    self.adapter.load_model.reset_mock()
                    sampled = False

                    def inspect(ref):
                        if sampled and case == "inspect error":
                            raise RouterAdapterError("inspect failed")
                        if sampled and case == "rebound" and ref == self.running.name:
                            return replace(self.running, container_id="2" * 64)
                        return self.current

                    def docker(command, **_kwargs):
                        nonlocal sampled
                        self.assertEqual(command[:3], ["docker", "exec", self.running.container_id])
                        if command[3] == "ps":
                            self.adapter.unload_model.assert_called_once()
                            self.current = target
                            sampled = True
                            output = ""
                        elif command[4].startswith("--query-gpu="):
                            output = "0, GPU-router-test, GPU, 1024, 100, 924, 0, 0"
                        else:
                            output = ""
                        return SimpleNamespace(returncode=0, stdout=output)

                    def sample(contract):
                        if not self.adapter.unload_model.called:
                            return _gpu_snapshot(200, {31})
                        return DockerRouterCommandAdapter.gpu_snapshot(self.adapter, contract)

                    self.gpu.side_effect = sample
                    with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}), mock.patch.object(
                        self.adapter, "_inspect_container", side_effect=inspect,
                    ), mock.patch("modules.utils.local_llama_router.adapter.run_docker_command", side_effect=docker):
                        if case == "unchanged":
                            self.assertTrue(coordinator.finish(service="ocr", stop_container=False).verified)
                            self.assertEqual(coordinator.snapshot().state, RouterState.CONTAINER_READY)
                            self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)
                        else:
                            with self.assertRaises((RouterReleaseError, RouterOwnershipError)):
                                coordinator.finish(service="ocr", stop_container=False)
                            self.assertFalse(coordinator.snapshot().release_evidence.verified)
                            self._assert_release_blocks_load(coordinator)
                        self.assertTrue(sampled)
                        self.adapter.unload_model.assert_called_once()
                        self.adapter.load_model.assert_not_called()
                        self.assertEqual(self.stops, [])

    def test_terminal_retry_after_models_error_preserves_first_failure_on_drift(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                coordinator = self._prepare()
                self._load_ocr(coordinator)
                self.adapter.load_model.reset_mock()
                with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}):
                    with mock.patch.object(
                        self.adapter, "model_snapshot", side_effect=RouterAdapterError("GET /models 503"),
                    ), self.assertRaisesRegex(RouterReleaseError, "503"):
                        coordinator.stop(service="ocr")
                    first = coordinator.snapshot()
                    with mock.patch.object(
                        self.adapter, "_inspect_container", side_effect=RouterAdapterError("inspect failed"),
                    ), self.assertRaises(RouterReleaseError):
                        coordinator.stop(service="ocr")
                    self.assertEqual(coordinator.snapshot().failure, first.failure)
                    self._assert_release_blocks_load(coordinator)
                    for case, target in self._changed_targets().items():
                        with self.subTest(case=case):
                            self.current = target
                            with self.assertRaises(RouterReleaseError):
                                coordinator.stop(service="ocr")
                            self.assertEqual(coordinator.snapshot().failure, first.failure)
                            self.assertIs(coordinator.snapshot().release_evidence, first.release_evidence)
                            self._assert_release_blocks_load(coordinator)
                            self.adapter.unload_model.assert_not_called()
                            self.adapter.load_model.assert_not_called()
                            self.assertEqual(self.stops, [])

    def test_missing_prepared_target_after_models_error_keeps_first_failure_and_lease(self) -> None:
        for strict in ("", "1"):
            with self.subTest(strict=strict):
                self.stops.clear()
                coordinator = self._prepare()
                self._load_ocr(coordinator)
                self.adapter.load_model.reset_mock()
                missing = replace(self.exited, exists=False, container_id="", started_at="", labels={})
                unavailable = _gpu_snapshot(100, set())
                unavailable["driver_processes"]["query_available"] = False
                coordinator._gpu_sampler = mock.Mock(return_value=unavailable)
                with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}):
                    with mock.patch.object(
                        self.adapter, "model_snapshot", side_effect=RouterAdapterError("GET /models 503"),
                    ), self.assertRaisesRegex(RouterReleaseError, "503"):
                        coordinator.finish(service="ocr", stop_container=True)
                    first = coordinator.snapshot()
                    self.current = missing
                    with self.assertRaises(RouterReleaseError):
                        coordinator.finish(service="ocr", stop_container=True)
                    self.assertIn("503", coordinator.snapshot().failure)
                    self.assertIs(coordinator.snapshot().release_evidence, first.release_evidence)
                    self._assert_release_blocks_load(coordinator)
                    self.adapter.unload_model.assert_not_called()
                    self.adapter.load_model.assert_not_called()
                    self.assertEqual(self.stops, [])

                    # A transient lookup failure must not cache absence as a stop attempt.
                    self.current = self.running
                    coordinator._gpu_sampler = _SequenceSampler([_gpu_snapshot(200, {7}), _gpu_snapshot(100, {7})])
                    result = coordinator.finish(service="ocr", stop_container=True)
                    self.assertTrue(result.verified)
                    self.assertEqual(self.stops, [self.running.container_id])
                    self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                    self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)

    def test_failed_compose_without_a_new_target_does_not_inherit_previous_acquisition(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(100, {7}))
        self.assertTrue(coordinator.finish(service="ocr", stop_container=True).verified)
        self.stops.clear()
        self.current = replace(self.exited, exists=False, container_id="", started_at="", labels={})
        with mock.patch.object(
            self.adapter, "_run_compose", side_effect=RouterAdapterError("startup failed before creation"),
        ), mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}):
            with self.assertRaisesRegex(RouterSetupError, "startup failed before creation"):
                coordinator.prepare(self.spec, service="ocr")
        self.assertEqual(self.stops, [])
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)

    def test_prepared_idle_target_loss_is_not_an_absent_startup_target(self) -> None:
        coordinator = self._prepare()
        self.current = replace(self.exited, exists=False, container_id="", started_at="", labels={})
        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}), mock.patch.object(
            self.adapter, "stop_pair", wraps=self.adapter.stop_pair,
        ) as stop:
            for _ in range(2):
                with self.assertRaises(RouterReleaseError):
                    coordinator.finish(service="ocr", stop_container=True)
                self._assert_release_blocks_load(coordinator)
            stop.assert_not_called()
        self.assertEqual(self.stops, [])

    def test_same_alias_cannot_authorize_a_post_after_target_loss(self) -> None:
        for strict in ("", "1"):
            for terminal in (False, True):
                with self.subTest(strict=strict, terminal=terminal):
                    coordinator = self._prepare()
                    self._load_ocr(coordinator)
                    self.adapter.load_model.reset_mock()
                    self.current = replace(self.exited, exists=False, container_id="", started_at="", labels={})
                    self.adapter.unload_model.side_effect = lambda *a, **kw: DockerRouterCommandAdapter.unload_model(
                        self.adapter, *a, **kw,
                    )
                    with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: strict}), mock.patch.object(
                        self.adapter, "_request_json", side_effect=RouterAdapterError("unexpected POST"),
                    ) as post:
                        with self.assertRaises(RouterReleaseError):
                            coordinator.finish(service="ocr", stop_container=terminal)
                        post.assert_not_called()
                        self._assert_release_blocks_load(coordinator)
                    self.assertEqual(self.stops, [])
                    self.adapter.load_model.assert_not_called()

    def test_model_posts_recheck_prepared_lifetime_after_cancellation_probe(self) -> None:
        self._prepare()
        for method in (self.adapter.load_model, self.adapter.unload_model):
            for field, changed in (
                ("missing", replace(self.exited, exists=False, container_id="")),
                ("id", replace(self.running, container_id="2" * 64)),
                ("start", replace(self.running, started_at="another-start")),
                ("pid", replace(self.running, pid=101)),
                ("name", replace(self.running, name="replacement")),
                ("labels", replace(self.running, labels={})),
                ("bindings", replace(self.running, ports={})),
                ("exited", replace(self.running, running=False, status="exited", pid=None)),
            ):
                with self.subTest(method=method.__name__, field=field), mock.patch.object(
                    self.adapter, "_request_json",
                ) as post:
                    self.current = self.running

                    def change_target():
                        self.current = changed
                        return False

                    with self.assertRaises(RouterAdapterOwnershipError):
                        method(self.spec.pair, self.spec.ocr_model.alias, cancel_checker=change_target)
                    post.assert_not_called()
            with mock.patch.object(self.adapter, "_request_json") as post:
                self.current = self.running
                method(self.spec.pair, self.spec.ocr_model.alias)
                post.assert_called_once()

    def test_name_rebound_after_successful_gpu_sample_blocks_terminal_post(self) -> None:
        coordinator = self._prepare()
        self._load_ocr(coordinator)
        self.adapter.load_model.reset_mock()
        self.adapter.unload_model.side_effect = lambda *a, **kw: DockerRouterCommandAdapter.unload_model(
            self.adapter, *a, **kw,
        )
        replacement = replace(self.running, container_id="2" * 64)
        with mock.patch.object(
            self.adapter, "_inspect_container",
            side_effect=lambda ref: self.running if ref == self.running.container_id else replacement,
        ), mock.patch.object(self.adapter, "_request_json", side_effect=RouterAdapterError("unexpected POST")) as post:
            with self.assertRaises(RouterReleaseError):
                coordinator.finish(service="ocr", stop_container=True)
            post.assert_not_called()
            self._assert_release_blocks_load(coordinator)
        self.assertEqual(self.stops, [])
        self.adapter.load_model.assert_not_called()

    def test_lifetime_must_still_be_stopped_after_last_gpu_sample(self) -> None:
        for phase in ("workerless", "loaded", "strict retry"):
            with self.subTest(phase=phase):
                self.stops.clear()
                coordinator = self._prepare(_gpu_snapshot(200, {7}))
                if phase == "loaded":
                    self._load_ocr(coordinator)
                elif phase == "strict retry":
                    with self.assertRaisesRegex(RouterReleaseError, "timeout"):
                        coordinator.finish(service="ocr", stop_container=True)

                def sample():
                    if self.current.running:
                        return _gpu_snapshot(200, {7})
                    self.current = replace(self.running, started_at="new-start", pid=101)
                    return _gpu_snapshot(100, {7})

                coordinator._gpu_sampler = sample
                with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: "1" if phase == "strict retry" else ""}):
                    with self.assertRaises((RouterReleaseError, RouterOwnershipError)):
                        coordinator.finish(service="ocr", stop_container=True)
                self.assertEqual(self.stops, [self.running.container_id])
                self.assertFalse(coordinator.snapshot().release_evidence.verified)
                self._assert_release_blocks_load(coordinator)

    def test_diagnostic_mode_retains_lease_when_host_processes_are_unproven(self) -> None:
        for loaded in (False, True):
            for phase in ("before", "after", "external change", "query error"):
                with self.subTest(loaded=loaded, phase=phase):
                    self.stops.clear()
                    coordinator = self._prepare()
                    if loaded:
                        self._load_ocr(coordinator)
                    before = _gpu_snapshot(200, {7})
                    after = _gpu_snapshot(100, {7, 9} if phase == "external change" else {7})
                    if phase in ("before", "after"):
                        sample = before if phase == "before" else after
                        sample["driver_processes"]["query_available"] = False
                    coordinator._gpu_sampler = mock.Mock(side_effect=[
                        before, RuntimeError("PID query failed") if phase == "query error" else after,
                    ])
                    with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}):
                        if loaded:
                            with self.assertRaises(RouterReleaseError):
                                coordinator.finish(service="ocr", stop_container=True)
                        else:
                            result = coordinator.finish(service="ocr", stop_container=True)
                            self.assertFalse(result.verified)
                    self.assertEqual(self.stops, [self.running.container_id])
                    self.assertFalse(coordinator.snapshot().release_evidence.verified)
                    self._assert_release_blocks_load(coordinator)

    def test_confirmed_process_return_with_only_memory_noise_keeps_diagnostic_policy(self) -> None:
        for loaded in (False, True):
            with self.subTest(loaded=loaded):
                self.stops.clear()
                coordinator = self._prepare(_gpu_snapshot(200, {7}))
                if loaded:
                    self._load_ocr(coordinator)
                with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}):
                    result = coordinator.finish(service="ocr", stop_container=True)
                self.assertEqual(result.vram["status"], "timeout")
                self.assertTrue(result.vram["process_set_verified"])
                self.assertFalse(result.verified)
                self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
                self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)

    def test_restarted_compose_target_retains_lease_on_cancelled_cleanup(self) -> None:
        coordinator = self._prepare()
        self.current = replace(self.running, pid=101)
        with self.assertRaises(RouterReleaseError):
            coordinator.finish(service="ocr", stop_container=True, cancel_checker=lambda: True)
        self._assert_release_blocks_load(coordinator)
        self.assertEqual(self.stops, [])

    def test_compose_target_cannot_be_replaced_by_another_lifetime(self) -> None:
        self._prepare()
        for changes in ({"started_at": "new-start"}, {"pid": 101}, {"started_at": "new-start", "pid": 101}):
            with self.subTest(changes=changes):
                self.current = replace(self.running, **changes)
                self.stops.clear()
                try:
                    self.adapter.stop_pair(self.contract)
                except RouterAdapterOwnershipError:
                    pass
                self.assertEqual(self.stops, [])

    def test_vm_worker_pid_is_never_proof_of_windows_host_ownership(self) -> None:
        self._prepare()
        self.pids.return_value = frozenset({31})
        self.gpu.return_value = _gpu_snapshot(200, {31})
        for platform, interop in (("nt", ""), ("posix", "synthetic")):
            with self.subTest(platform=platform), mock.patch(
                "modules.utils.local_llama_router.adapter.os.name", platform,
            ), mock.patch.dict(os.environ, {"WSL_INTEROP": interop}):
                evidence = self.adapter.terminal_gpu_evidence(self.contract)
                self.assertTrue(evidence.pid_namespace_hidden)
                self.assertEqual(evidence.internal_process_ids, frozenset({31}))
                self.assertEqual(evidence.host_process_ids, frozenset())

    def test_failed_pid_query_cannot_turn_visible_driver_into_verified_idle_stop(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(100, {7}))
        self.pids.return_value = None
        self.gpu.return_value = _gpu_snapshot(200, {31})
        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}):
            result = coordinator.finish(service="ocr", stop_container=True)
        self.assertEqual(self.stops, [self.running.container_id])
        self.assertFalse(result.verified)
        self._assert_release_blocks_load(coordinator)

    def test_strict_failed_pid_query_retains_release_failure(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(100, {7}))
        self.pids.return_value = None
        self.gpu.return_value = _gpu_snapshot(200, {31})
        with self.assertRaises(RouterReleaseError):
            coordinator.finish(service="ocr", stop_container=True)
        self.assertEqual(self.stops, [self.running.container_id])
        self._assert_release_blocks_load(coordinator)
        self.assertFalse(coordinator.snapshot().release_evidence.verified)
        with self.assertRaises(RouterReleaseError):
            coordinator.finish(service="ocr", stop_container=True)
        self.assertEqual(self.stops, [self.running.container_id])
        self._assert_release_blocks_load(coordinator)

    def test_unmatched_pid_and_failed_worker_probe_are_not_empty_sets(self) -> None:
        self._prepare()
        unavailable = _gpu_snapshot(200, set(), router_worker_ids=set())
        unavailable["router_worker_processes"]["query_available"] = False
        for snapshot in (_gpu_snapshot(200, {31}), unavailable):
            with self.subTest(snapshot=snapshot):
                self.gpu.return_value = snapshot
                evidence = self.adapter.terminal_gpu_evidence(self.contract)
                self.assertFalse(evidence.process_evidence_available)

    def test_pid_probe_timeout_preserves_stop_identity_and_blocks_next_load(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(100, {7}))
        self.pids.side_effect = RuntimeError("process query timed out")
        with mock.patch.dict(os.environ, {GPU_RELEASE_ENFORCEMENT_ENV: ""}):
            result = coordinator.finish(service="ocr", stop_container=True)
        self.assertFalse(result.verified)
        self.assertEqual(self.stops, [self.running.container_id])
        self._assert_release_blocks_load(coordinator)

    def test_confirmed_empty_worker_set_allows_terminal_cleanup_despite_cancel(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(100, {7}))
        result = coordinator.finish(service="ocr", stop_container=True, cancel_checker=lambda: True)
        self.assertTrue(result.verified)
        self.assertEqual(self.stops, [self.running.container_id])
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)

    def test_strict_workerless_retry_accepts_baseline_only_for_original_stop(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(200, {7}), _gpu_snapshot(100, {7}))
        with self.assertRaisesRegex(RouterReleaseError, "timeout"):
            coordinator.finish(service="ocr", stop_container=True)
        self._assert_release_blocks_load(coordinator)
        self.assertEqual(coordinator.snapshot().release_evidence.vram["status"], "timeout")
        self.assertEqual(self.stops, [self.running.container_id])
        try:
            result = coordinator.finish(service="ocr", stop_container=True)
        except RouterReleaseError as exc:
            self.fail(f"Same-lifetime retry rejected the restored GPU baseline: {exc}")
        self.assertTrue(result.verified)
        self.assertEqual(coordinator.snapshot().state, RouterState.IDLE)
        self.assertIsNone(coordinator._fallback_arbiter.snapshot().active_model)
        self.gpu.assert_called_once()
        self.assertEqual(self.stops, [self.running.container_id])

        # The next generation can acquire the lease and load a different model.
        self.current = replace(self.exited, exists=False, container_id="")
        models = _FakeAdapter(self.contract)
        self.gpu.side_effect = [_gpu_snapshot(100, set()), _gpu_snapshot(1200, {31})]
        with mock.patch.object(self.adapter, "model_snapshot", side_effect=models.model_snapshot), mock.patch.object(
            self.adapter, "load_model", side_effect=models.load_model,
        ), mock.patch.object(self.adapter, "owned_gpu_process_ids", return_value=frozenset({31})):
            coordinator.load(self.spec, self.spec.gemma_model.alias, service="gemma")
        self.assertEqual(models.load_calls, [self.spec.gemma_model.alias])
        self.assertEqual(coordinator.snapshot().state, RouterState.GEMMA_LOADED)
        self.assertEqual(coordinator._fallback_arbiter.snapshot().active_model, "gemma")

    def test_workerless_retry_rejects_restart_even_after_baseline_returns(self) -> None:
        coordinator = self._prepare(_gpu_snapshot(200, {7}), _gpu_snapshot(100, {7}))
        with self.assertRaisesRegex(RouterReleaseError, "timeout"):
            coordinator.finish(service="ocr", stop_container=True)
        self.current = replace(self.running, started_at="another-start", pid=101)
        with self.assertRaises(RouterReleaseError):
            coordinator.finish(service="ocr", stop_container=True)
        self.assertEqual(self.stops, [self.running.container_id])
        self._assert_release_blocks_load(coordinator)
        self.assertEqual(coordinator.snapshot().release_evidence.vram["status"], "timeout")


class RouterTerminalLifecycleEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = _spec()
        self.contract = _contract(self.spec)
        self.adapter = DockerRouterCommandAdapter()
        self.container_id = "1" * 64
        self.evidence = RouterTerminalGpuEvidence(
            container_id=self.container_id,
            started_at="router-start",
            container_pid=100,
            ownership_labels=dict(self.contract.ownership_labels),
            pid_namespace_hidden=False,
            host_process_ids=frozenset({90}),
            container_process_ids=frozenset({31}),
            driver_process_ids=frozenset({31}),
            worker_process_ids=frozenset(),
            gpu_uuid="GPU-router-test",
            process_evidence_available=True,
        )

    def _inspection(self, **changes):
        values = {
            "name": self.spec.pair.container_name,
            "exists": True,
            "running": False,
            "image": self.contract.image_ref,
            "image_id": self.contract.image_id,
            "labels": dict(self.contract.ownership_labels),
            "command": self.contract.server_args,
            "entrypoint": self.contract.entrypoint,
            "ports": {},
            "mounts": (),
            "device_requests": (),
            "pid": None,
            "container_id": self.container_id,
            "status": "exited",
            "started_at": "router-start",
        }
        values.update(changes)
        return RouterContainerInspection(**values)

    def test_stopped_retry_accepts_the_same_container_lifecycle(self) -> None:
        inspection = self._inspection()
        with mock.patch.object(
            self.adapter, "_inspect_container", return_value=inspection
        ), mock.patch.object(self.adapter, "_assert_container_contract"):
            self.adapter.verify_terminal_stop(
                self.contract,
                self.evidence,
                require_stopped=True,
            )

    def test_stopped_retry_accepts_exact_captured_stale_fingerprint(self) -> None:
        stale_labels = dict(self.contract.ownership_labels)
        stale_labels[ROUTER_FINGERPRINT_LABEL] = "a" * 64
        inspection = self._inspection(
            labels=stale_labels,
            configured_ports={
                "8080/tcp": [
                    {"HostIp": "127.0.0.1", "HostPort": str(self.spec.pair.ocr_port)},
                    {"HostIp": "127.0.0.1", "HostPort": str(self.spec.pair.gemma_port)},
                ]
            },
            mounts=(
                {
                    "Type": "volume",
                    "Name": self.contract.ocr_model.volume_name,
                    "Destination": "/models/ocr",
                    "RW": False,
                },
                {
                    "Type": "volume",
                    "Name": self.contract.gemma_model.volume_name,
                    "Destination": "/models/gemma",
                    "RW": False,
                },
                {
                    "Type": "bind",
                    "Source": str(self.contract.pair.preset_file),
                    "Destination": "/router/models.ini",
                    "RW": False,
                },
            ),
            device_requests=({"Capabilities": [["gpu"]]},),
        )
        self.adapter._stop_target = inspection
        evidence = replace(self.evidence, ownership_labels=stale_labels)
        with mock.patch.object(
            self.adapter, "_inspect_container", return_value=inspection
        ), mock.patch.object(
            self.adapter, "_file_sha256", return_value=self.contract.preset_sha256
        ):
            self.adapter.verify_terminal_stop(
                self.contract,
                evidence,
                require_stopped=True,
            )

    def test_stopped_retry_rejects_foreign_replaced_or_restarted_container(self) -> None:
        cases = (
            ("foreign", {"labels": {}}),
            ("replaced", {"container_id": "2" * 64}),
            ("restarted", {"started_at": "new-router-start"}),
        )
        for name, changes in cases:
            with self.subTest(case=name):
                inspection = self._inspection(**changes)
                with mock.patch.object(
                    self.adapter, "_inspect_container", return_value=inspection
                ), self.assertRaises(RouterAdapterOwnershipError):
                    self.adapter.verify_terminal_stop(
                        self.contract,
                        self.evidence,
                        require_stopped=False,
                    )

    def test_windows_does_not_correlate_docker_vm_pids_with_host_processes(self) -> None:
        running = self._inspection(
            running=True,
            pid=100,
            status="running",
        )
        snapshot = _gpu_snapshot(500.0, {31})
        with mock.patch.object(
            self.adapter,
            "_inspect_prepared_container",
            side_effect=[running, running],
        ), mock.patch.object(
            self.adapter,
            "_container_process_ids",
            side_effect=lambda _inspection, *, host: frozenset({90} if host else {31}),
        ), mock.patch.object(
            self.adapter, "gpu_snapshot", return_value=snapshot
        ), mock.patch("modules.utils.local_llama_router.adapter.os.name", "nt"):
            evidence = self.adapter.terminal_gpu_evidence(self.contract)

        self.assertEqual(evidence.host_process_ids, frozenset())
        self.assertTrue(evidence.pid_namespace_hidden)
        self.assertEqual(evidence.driver_process_ids, frozenset({31}))
        self.assertEqual(evidence.container_process_ids, frozenset({31}))

    def test_native_host_and_container_pid_namespaces_stay_separate(self) -> None:
        running = self._inspection(
            running=True,
            pid=100,
            status="running",
        )
        with mock.patch.object(
            self.adapter,
            "_inspect_prepared_container",
            side_effect=[running, running],
        ), mock.patch.object(
            self.adapter,
            "_container_process_ids",
            side_effect=lambda _inspection, *, host: frozenset({90} if host else {31}),
        ), mock.patch.object(
            self.adapter, "gpu_snapshot", return_value=_gpu_snapshot(500.0, {90})
        ), mock.patch("modules.utils.local_llama_router.adapter.os.name", "posix"), mock.patch.dict(
            os.environ, {"WSL_INTEROP": ""}
        ):
            evidence = self.adapter.terminal_gpu_evidence(self.contract)

        self.assertEqual(evidence.host_process_ids, frozenset({90}))
        self.assertFalse(evidence.pid_namespace_hidden)
        self.assertEqual(evidence.driver_process_ids, frozenset({90}))
        self.assertEqual(evidence.container_process_ids, frozenset({31}))
        self.assertNotEqual(evidence.driver_process_ids, evidence.container_process_ids)

    def test_process_query_failure_preserves_lifecycle_without_gpu_proof(self) -> None:
        running = self._inspection(
            running=True,
            pid=100,
            status="running",
        )
        with mock.patch.object(
            self.adapter,
            "_inspect_prepared_container",
            side_effect=[running, running],
        ), mock.patch.object(
            self.adapter, "_container_process_ids", return_value=None
        ), mock.patch.object(
            self.adapter, "gpu_snapshot", return_value=_gpu_snapshot(500.0, {31})
        ), mock.patch("modules.utils.local_llama_router.adapter.os.name", "nt"):
            evidence = self.adapter.terminal_gpu_evidence(self.contract)

        self.assertEqual(evidence.container_id, self.container_id)
        self.assertEqual(evidence.started_at, "router-start")
        self.assertEqual(evidence.internal_process_ids, frozenset())


if __name__ == "__main__":
    unittest.main()
