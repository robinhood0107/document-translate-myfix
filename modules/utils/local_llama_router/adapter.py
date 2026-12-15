"""Docker and HTTP adapter for the managed local llama.cpp Router."""

from __future__ import annotations

import copy
import errno
import json
import os
import re
import shlex
import socket
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence
from urllib.parse import quote

import requests

from modules.utils.exceptions import OperationCancelledError
from modules.utils.gpu_handoff import router_gpu_process_set
from modules.utils.gpu_metrics import parse_router_gpu_compute_processes
from modules.utils.llama_cpp_runtime import (
    DEFAULT_MANAGED_RUNTIME_STOP_TIMEOUT_SEC,
    inspect_llama_cpp_version_from_image,
    resolve_docker_compose_command,
    run_docker_command,
)

from .contracts import (
    ROUTER_FINGERPRINT_LABEL,
    ROUTER_OWNER_LABEL,
    ROUTER_OWNER_VALUE,
    ROUTER_PAIR_LABEL,
    ROUTER_PROJECT_NAME,
    ROUTER_PROJECT_LABEL,
    ROUTER_SERVICE_LABEL,
    ROUTER_SERVICE_NAME,
    RouterPair,
    RouterPairKind,
    RouterRuntimeContract,
    RouterRuntimeSpec,
    build_router_contract,
    canonical_sha256,
    expected_router_server_args,
    router_container_name,
    router_environment,
)


_ROUTER_PAIR_LABEL_VALUES = frozenset(kind.value for kind in RouterPairKind)
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}")
_SETUP_GUIDANCE = "Run the matching setup BAT and start Comic Translate again."


class RouterAdapterError(RuntimeError):
    """The local Docker/Router runtime cannot satisfy its product contract."""


class RouterAdapterOwnershipError(RouterAdapterError):
    """A port or container is not proven to belong to this Router."""


@dataclass(frozen=True)
class RouterContainerInspection:
    name: str
    exists: bool
    running: bool
    image: str
    image_id: str
    labels: Mapping[str, str]
    command: tuple[str, ...]
    entrypoint: tuple[str, ...]
    ports: Mapping[str, Any]
    mounts: tuple[Mapping[str, Any], ...]
    device_requests: tuple[Mapping[str, Any], ...]
    pid: int | None
    container_id: str
    status: str = ""
    started_at: str = ""
    configured_ports: Mapping[str, Any] | None = None

    def has_running_lifecycle(self) -> bool:
        return bool(
            self.exists
            and _CONTAINER_ID.fullmatch(self.container_id)
            and self.started_at
            and self.running
            and self.status == "running"
            and self.pid is not None
        )

    def owned_by_router(self) -> bool:
        pair = self.labels.get(ROUTER_PAIR_LABEL, "")
        return bool(
            str(self.labels.get(ROUTER_OWNER_LABEL, "")) == ROUTER_OWNER_VALUE
            and pair in _ROUTER_PAIR_LABEL_VALUES
            and self.name == router_container_name(RouterPairKind(pair))
            and re.fullmatch(r"[0-9a-f]{64}", self.labels.get(ROUTER_FINGERPRINT_LABEL) or "")
            and self.labels.get(ROUTER_SERVICE_LABEL) == ROUTER_SERVICE_NAME
            and self.labels.get(ROUTER_PROJECT_LABEL)
            in {ROUTER_PROJECT_NAME, RouterPairKind(pair).compose_project}
        )

    def owned_by(self, contract: RouterRuntimeContract) -> bool:
        expected = contract.ownership_labels
        return all(
            str(self.labels.get(key, "")) == str(value)
            for key, value in expected.items()
        )


@dataclass(frozen=True)
class RouterModelSnapshot:
    loaded_models: tuple[str, ...]
    loaded_count: int
    slots_idle: bool
    slots: tuple[Mapping[str, Any], ...]
    raw_models: Mapping[str, Any]
    raw_slots: Any
    transitional_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class RouterTerminalGpuEvidence:
    container_id: str
    started_at: str
    container_pid: int | None
    ownership_labels: Mapping[str, str]
    pid_namespace_hidden: bool
    host_process_ids: frozenset[int]
    container_process_ids: frozenset[int]
    driver_process_ids: frozenset[int]
    worker_process_ids: frozenset[int]
    gpu_uuid: str
    process_evidence_available: bool

    @property
    def internal_process_ids(self) -> frozenset[int]:
        return self.driver_process_ids | self.worker_process_ids


class RouterCommandAdapter(Protocol):
    """Narrow I/O boundary consumed by the typed Router coordinator."""

    def build_contract(
        self,
        spec: RouterRuntimeSpec,
        *,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> RouterRuntimeContract: ...

    def prepare(
        self,
        contract: RouterRuntimeContract,
        *,
        on_start: Callable[[], None],
        on_acquired: Callable[[], None] | None = None,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> RouterContainerInspection: ...

    def verify_running_target(self, pair: RouterPair) -> None: ...

    def model_snapshot(
        self,
        pair: RouterPair,
        *,
        timeout_sec: float = 5.0,
        include_slots: bool = True,
    ) -> RouterModelSnapshot: ...

    def load_model(
        self,
        pair: RouterPair,
        model_alias: str,
        *,
        timeout_sec: float = 180.0,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None: ...

    def unload_model(
        self,
        pair: RouterPair,
        model_alias: str,
        *,
        timeout_sec: float = 60.0,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None: ...

    def assert_implicit_autoload_rejected(
        self,
        pair: RouterPair,
        model_alias: str,
    ) -> None: ...

    def stop_pair(
        self,
        contract: RouterRuntimeContract,
        *,
        allow_stale_owned_fingerprint: bool = False,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None: ...

    def stop_owned_port_occupants(
        self,
        contract: RouterRuntimeContract,
        *,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None: ...

    def stop_owned_pair_ports(
        self,
        pair: RouterPair,
        *,
        cancel_checker: Callable[[], bool] | None = None,
        reject_foreign: bool = True,
        require_ports_free: bool = True,
    ) -> tuple[str, ...]: ...

    def owned_gpu_process_ids(
        self,
        contract: RouterRuntimeContract,
    ) -> frozenset[int]: ...

    def terminal_gpu_evidence(
        self,
        contract: RouterRuntimeContract,
    ) -> RouterTerminalGpuEvidence | None: ...

    def verify_terminal_stop(
        self,
        contract: RouterRuntimeContract,
        evidence: RouterTerminalGpuEvidence,
        *,
        require_stopped: bool,
    ) -> None: ...


class DockerRouterCommandAdapter:
    """Fail-closed Router adapter backed by Docker Compose and Router APIs."""

    _HEALTH_POLL_SEC = 0.25
    _PORT_RELEASE_TIMEOUT_SEC = 3.0

    def __init__(
        self,
        *,
        request_session: requests.Session | None = None,
    ) -> None:
        self._session = request_session or requests.Session()
        self._compose_command: tuple[str, ...] | None = None
        self._stop_target: RouterContainerInspection | None = None
        self._ready_pair: RouterPair | None = None
        self._pre_start_container_id: str | None = None
        self._prepare_fingerprint: str | None = None
        self._reuse_container_id: str | None = None

    def build_contract(
        self,
        spec: RouterRuntimeSpec,
        *,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> RouterRuntimeContract:
        pair = spec.pair
        if not pair.compose_file.is_file():
            raise RouterAdapterError(
                f"Router compose file is missing: {pair.compose_file}"
            )
        if not pair.preset_file.is_file():
            raise RouterAdapterError(
                f"Router models preset is missing: {pair.preset_file}"
            )
        self._raise_if_cancelled(cancel_checker, "before Router contract inspection")
        try:
            image = self._inspect_image(spec.image_ref, cancel_checker=cancel_checker)
        except (OSError, RuntimeError) as exc:
            raise RouterAdapterError(f"{exc}\n{_SETUP_GUIDANCE}") from exc
        image_id = str(image.get("Id") or "").strip()
        if not image_id:
            raise RouterAdapterError(
                f"Docker did not report an image ID for Router image {spec.image_ref}."
            )
        repo_digest = self._select_repo_digest(image)
        if not repo_digest:
            raise RouterAdapterError(
                f"Docker did not report a repository digest for Router image {spec.image_ref}."
            )
        entrypoint = self._string_tuple((image.get("Config") or {}).get("Entrypoint"))
        if not entrypoint:
            raise RouterAdapterError("Router image has no inspectable entrypoint.")
        try:
            binary_version = inspect_llama_cpp_version_from_image(
                spec.image_ref,
                cancel_checker=cancel_checker,
            )
        except (OSError, RuntimeError) as exc:
            raise RouterAdapterError(
                f"Router llama.cpp binary version could not be inspected.\n{exc}\n{_SETUP_GUIDANCE}"
            ) from exc
        if not binary_version:
            raise RouterAdapterError(
                "Router llama.cpp binary version could not be inspected."
            )

        preset_sha256 = self._file_sha256(pair.preset_file)
        provisional_env = self._compose_environment_for_spec(
            spec,
            fingerprint="<computed>",
            preset_sha256=preset_sha256,
        )
        project = self._compose_project(pair, self._inspect_container(pair.container_name))
        provisional_config = self._resolved_compose_config(
            pair,
            project=project,
            environment=provisional_env,
            cancel_checker=cancel_checker,
        )
        normalized_config = self._normalize_dynamic_values(
            provisional_config,
            dynamic_values={"<computed>", "unprepared"},
        )
        service = self._service_config(normalized_config)
        self._assert_resolved_compose_contract(spec, normalized_config)
        effective_environment = self._service_environment(service)
        server_args = self._string_tuple(service.get("command"))
        expected_args = expected_router_server_args(pair)
        if server_args != expected_args:
            raise RouterAdapterError(
                "Router compose command differs from the explicit no-autoload contract."
            )
        contract = build_router_contract(
            spec=spec,
            image_id=image_id,
            repo_digest=repo_digest,
            entrypoint=entrypoint,
            binary_version=binary_version,
            resolved_compose_config=normalized_config,
            effective_environment=effective_environment,
            port_mapping=self._service_ports(service),
            volume_mapping=self._service_volumes(service),
            device_mapping=self._service_devices(service),
            server_args=server_args,
            preset_sha256=preset_sha256,
        )
        effective_env = router_environment(contract)
        resolved_actual = self._resolved_compose_config(
            pair,
            project=project,
            environment=effective_env,
            cancel_checker=cancel_checker,
        )
        normalized_actual = self._normalize_dynamic_values(
            resolved_actual,
            dynamic_values={contract.fingerprint, "unprepared", "<computed>"},
        )
        if normalized_actual != normalized_config:
            raise RouterAdapterError(
                "Router resolved Compose config changed after the fingerprint was applied."
            )
        return contract

    def prepare(
        self,
        contract: RouterRuntimeContract,
        *,
        on_start: Callable[[], None],
        on_acquired: Callable[[], None] | None = None,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> RouterContainerInspection:
        self._stop_target = None
        self._ready_pair = None
        self._pre_start_container_id = None
        self._prepare_fingerprint = None
        self._reuse_container_id = None
        previous = self._inspect_container(contract.pair.container_name)
        self._assert_project_selection(contract, previous, cancel_checker=cancel_checker)

        reuse_stopped = self._can_reuse_stopped_container(previous, contract)

        def retain_failed_stop(inspection: RouterContainerInspection, verified: bool) -> None:
            self._stop_target = inspection
            self._prepare_fingerprint = contract.fingerprint
            on_start()
            if verified and on_acquired is not None:
                on_acquired()

        self.stop_owned_port_occupants(
            contract,
            expected_target=previous,
            cancel_checker=cancel_checker,
            on_stop_failure=retain_failed_stop,
            require_pair_stopped=reuse_stopped,
        )
        if reuse_stopped:
            inspection = self._start_stopped_container(
                previous, contract, on_start=on_start, cancel_checker=cancel_checker,
            )
        else:
            environment = router_environment(contract)
            self._assert_project_selection(contract, previous, cancel_checker=cancel_checker)
            self._raise_if_cancelled(cancel_checker, "before Router Compose startup")
            current = self._inspect_container(contract.pair.container_name)
            if (
                current.exists != previous.exists
                or current.container_id != previous.container_id
                or (current.exists and (
                    current.name != previous.name
                    or current.labels != previous.labels
                    or not current.started_at
                    or current.started_at != previous.started_at
                    or current.running
                    or current.status != "exited"
                    or current.pid is not None
                ))
            ):
                raise RouterAdapterOwnershipError("Router target changed before Compose startup.")
            on_start()
            self._pre_start_container_id = previous.container_id
            self._prepare_fingerprint = contract.fingerprint
            self._run_compose(
                contract.pair,
                ("up", "-d", "--no-deps", "--force-recreate", "--pull", "never", ROUTER_SERVICE_NAME),
                project=contract.compose_project,
                environment=environment,
                cancel_checker=cancel_checker,
            )
            inspection = self._inspect_prepared_container(contract)
        self._assert_container_contract(inspection, contract)
        # Both Compose and exact restart have pinned a lifecycle before HTTP readiness.
        if on_acquired is not None and inspection.has_running_lifecycle():
            on_acquired()
        self._wait_for_health(contract.pair, cancel_checker=cancel_checker)
        snapshot = self.model_snapshot(contract.pair)
        if snapshot.loaded_count != 0 or not snapshot.slots_idle:
            raise RouterAdapterError(
                "Router did not start with zero loaded models and idle slots."
            )
        if self._reuse_container_id is not None:
            inspection = self._inspect_prepared_container(contract)
            self._assert_container_contract(inspection, contract)
        self._ready_pair = contract.pair
        return inspection

    @staticmethod
    def _compose_project(pair: RouterPair, inspection: RouterContainerInspection) -> str:
        if not inspection.exists:
            return pair.kind.compose_project
        if (
            inspection.name != pair.container_name
            or not inspection.owned_by_router()
            or inspection.labels.get(ROUTER_PAIR_LABEL) != pair.kind.value
        ):
            raise RouterAdapterOwnershipError("Router name is held by a different Compose target.")
        return inspection.labels[ROUTER_PROJECT_LABEL]

    def _assert_project_selection(
        self,
        contract: RouterRuntimeContract,
        inspection: RouterContainerInspection,
        *,
        cancel_checker: Callable[[], bool] | None,
    ) -> None:
        project = contract.compose_project
        if self._compose_project(contract.pair, inspection) != project:
            raise RouterAdapterOwnershipError("Router Compose project changed before startup.")
        # Compose가 기존의 다른 객체를 함께 바꾸지 못하도록 프로젝트의 전체 ID를 확인한다.
        result = run_docker_command(
            [
                "docker", "ps", "--all", "--no-trunc",
                "--filter", f"label={ROUTER_PROJECT_LABEL}={project}", "--format", "{{.ID}}",
            ],
            check=False,
            cancel_checker=cancel_checker,
        )
        ids = (result.stdout or "").split()
        expected = [inspection.container_id] if inspection.exists else []
        if result.returncode != 0 or ids != expected or any(_CONTAINER_ID.fullmatch(i) is None for i in ids):
            raise RouterAdapterOwnershipError("Router Compose project contains an unexpected object.")

    def _can_reuse_stopped_container(
        self, inspection: RouterContainerInspection, contract: RouterRuntimeContract,
    ) -> bool:
        if (
            not inspection.exists
            or inspection.running
            or inspection.status != "exited"
            or inspection.pid is not None
            or not inspection.started_at
            or _CONTAINER_ID.fullmatch(inspection.container_id) is None
            or inspection.image_id != contract.image_id
            or not inspection.owned_by(contract)
            or any(mount.get("RW") is not False for mount in inspection.mounts)
        ):
            return False
        try:
            self._assert_container_contract(inspection, contract, stopped=True)
        except (RouterAdapterError, OSError, ValueError):
            return False
        return True

    def _start_stopped_container(
        self,
        previous: RouterContainerInspection,
        contract: RouterRuntimeContract,
        *,
        on_start: Callable[[], None],
        cancel_checker: Callable[[], bool] | None,
    ) -> RouterContainerInspection:
        self._raise_if_cancelled(cancel_checker, "before restarting the stopped Router")
        if self._inspect_container(previous.container_id) != previous:
            raise RouterAdapterOwnershipError("Stopped Router changed before restart.")
        on_start()
        self._prepare_fingerprint = contract.fingerprint
        self._reuse_container_id = previous.container_id
        completed = run_docker_command(
            ["docker", "start", previous.container_id],
            check=False,
            cancel_checker=cancel_checker,
        )
        if completed.returncode != 0 or (completed.stdout or "").strip() != previous.container_id:
            raise RouterAdapterError("Docker did not acknowledge the exact Router start.")
        inspection = self._inspect_container(previous.container_id)
        if (
            not inspection.exists
            or inspection.container_id != previous.container_id
            or inspection.name != previous.name
            or inspection.labels != previous.labels
            or not inspection.started_at
            or inspection.started_at == previous.started_at
        ):
            raise RouterAdapterOwnershipError("A new Router lifecycle could not be verified.")
        self._stop_target = inspection
        return inspection

    def model_snapshot(
        self,
        pair: RouterPair,
        *,
        timeout_sec: float = 5.0,
        include_slots: bool = True,
    ) -> RouterModelSnapshot:
        models_payload = self._request_json(
            "GET",
            f"{pair.router_base_url}/models",
            timeout_sec=timeout_sec,
        )
        entries = models_payload.get("data")
        if not isinstance(entries, list):
            entries = models_payload.get("models")
        if not isinstance(entries, list):
            raise RouterAdapterError("Router model API did not return a model list.")
        loaded: list[str] = []
        transitional: list[str] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise RouterAdapterError("Router model API returned a non-object model entry.")
            raw_status = entry.get("status")
            if isinstance(raw_status, Mapping):
                status = str(raw_status.get("value") or "").strip().lower()
            else:
                status = str(raw_status or "").strip().lower()
            model_id = str(entry.get("id") or entry.get("name") or "").strip()
            if not status:
                raise RouterAdapterError("Router model API omitted a model status.")
            if status == "loaded":
                if not model_id:
                    raise RouterAdapterError("Router reported a loaded model without an identity.")
                loaded.append(model_id)
            elif status in {"loading", "unloading", "downloading"}:
                transitional.append(model_id or "<unnamed>")
            elif status not in {"unloaded", "sleeping"}:
                raise RouterAdapterError(f"Router returned an unknown model status: {status}")
        # Router-mode GET routes require a URL-encoded model query. Query
        # only loaded instances: when the model API proves zero loaded models,
        # there is no process with slots to drain and an unloaded-model GET
        # must not be allowed to autoload one just to inspect it.
        slot_payloads: dict[str, Any] = {}
        slots: list[Mapping[str, Any]] = []
        if include_slots:
            for model_alias in sorted(loaded):
                payload = self._request_payload(
                    "GET",
                    (
                        f"{pair.router_base_url}/slots?model="
                        f"{quote(model_alias, safe='')}&autoload=false"
                    ),
                    timeout_sec=timeout_sec,
                )
                slot_payloads[model_alias] = payload
                slots.extend(self._slots_list(payload))
        slots_idle = bool(
            not transitional
            and (
                not include_slots
                or all(not bool(slot.get("is_processing", False)) for slot in slots)
            )
        )
        return RouterModelSnapshot(
            loaded_models=tuple(sorted(loaded)),
            loaded_count=len(loaded),
            slots_idle=slots_idle,
            slots=tuple(copy.deepcopy(slot) for slot in slots),
            raw_models=copy.deepcopy(models_payload),
            raw_slots=copy.deepcopy(slot_payloads),
            transitional_models=tuple(sorted(transitional)),
        )

    def verify_running_target(self, pair: RouterPair) -> None:
        # A successful GET can come from a replacement serving the same alias.
        target = self._stop_target
        if (
            pair != self._ready_pair
            or target is None
            or target.name != pair.container_name
            or not target.owned_by_router()
            or target.labels.get(ROUTER_FINGERPRINT_LABEL) != self._prepare_fingerprint
        ):
            raise RouterAdapterOwnershipError("Router model target was not prepared.")
        self._verify_running_inspection(target, action="Router transition")

    def load_model(
        self,
        pair: RouterPair,
        model_alias: str,
        *,
        timeout_sec: float = 180.0,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None:
        self._raise_if_cancelled(cancel_checker, "before Router model load")
        self.verify_running_target(pair)
        self._request_json(
            "POST",
            f"{pair.router_base_url}/models/load",
            json_payload={"model": model_alias},
            timeout_sec=timeout_sec,
        )
        self._raise_if_cancelled(cancel_checker, "after Router model load")

    def unload_model(
        self,
        pair: RouterPair,
        model_alias: str,
        *,
        timeout_sec: float = 60.0,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None:
        self._raise_if_cancelled(cancel_checker, "before Router model unload")
        self.verify_running_target(pair)
        self._request_json(
            "POST",
            f"{pair.router_base_url}/models/unload",
            json_payload={"model": model_alias},
            timeout_sec=timeout_sec,
        )
        self._raise_if_cancelled(cancel_checker, "after Router model unload")

    def assert_implicit_autoload_rejected(
        self,
        pair: RouterPair,
        model_alias: str,
    ) -> None:
        """Prove a request cannot silently re-load an unloaded model."""

        try:
            response = self._session.post(
                f"{pair.router_base_url}/v1/chat/completions",
                json={
                    "model": model_alias,
                    "messages": [{"role": "user", "content": "router-contract"}],
                    "max_tokens": 1,
                    "stream": False,
                },
                timeout=15.0,
            )
        except requests.RequestException as exc:
            raise RouterAdapterError(
                "Router implicit-autoload contract probe could not reach the Router."
            ) from exc
        snapshot = self.model_snapshot(pair)
        if response.status_code < 400 or snapshot.loaded_count != 0:
            raise RouterAdapterError(
                "Router accepted an unloaded-model request or implicitly autoloaded it."
            )

    def stop_pair(
        self,
        contract: RouterRuntimeContract,
        *,
        allow_stale_owned_fingerprint: bool = False,
        cancel_checker: Callable[[], bool] | None = None,
    ) -> None:
        inspection = self._inspect_prepared_container(contract)
        if not inspection.exists:
            return
        if not inspection.owned_by_router() or (
            self._stop_target is None and inspection.name != contract.pair.container_name
        ):
            raise RouterAdapterOwnershipError(
                f"Refusing to stop foreign container {contract.pair.container_name}."
            )
        if (
            not allow_stale_owned_fingerprint
            and self._stop_target is None
            and not inspection.owned_by(contract)
        ):
            raise RouterAdapterOwnershipError(
                f"Refusing to stop Router container with a different ownership fingerprint: "
                f"{contract.pair.container_name}."
            )
        if not inspection.running:
            if inspection.status != "exited" or inspection.pid is not None:
                raise RouterAdapterOwnershipError("Stopped Router lifecycle is malformed.")
            return
        self._stop_inspection(
            inspection,
            cancel_checker=cancel_checker,
        )

    def _verify_running_inspection(
        self, inspection: RouterContainerInspection, *, action: str,
    ) -> None:
        if not inspection.has_running_lifecycle():
            raise RouterAdapterOwnershipError(f"Router lifecycle is incomplete before {action}.")
        for stage, reference in (("container-id", inspection.container_id), ("name-alias", inspection.name)):
            current = self._inspect_container(reference)
            changed_fields = tuple(
                field.name
                for field in fields(inspection)
                if getattr(current, field.name) != getattr(inspection, field.name)
            )
            if changed_fields:
                raise RouterAdapterOwnershipError(
                    f"Router changed before {action} "
                    f"(stage={stage}; fields={','.join(changed_fields)})."
                )

    def _stop_inspection(
        self,
        inspection: RouterContainerInspection,
        *,
        cancel_checker: Callable[[], bool] | None,
        on_verified: Callable[[], None] | None = None,
    ) -> None:
        self._raise_if_cancelled(cancel_checker, "before Router container stop")
        self._verify_running_inspection(inspection, action="stop")
        if on_verified is not None:
            on_verified()
        completed = run_docker_command(
            [
                "docker",
                "stop",
                "--time",
                str(DEFAULT_MANAGED_RUNTIME_STOP_TIMEOUT_SEC),
                inspection.container_id,
            ],
            check=False,
            cancel_checker=cancel_checker,
        )
        after = self._inspect_container(inspection.container_id)
        named_after = self._inspect_container(inspection.name)
        if (
            not after.exists
            or not named_after.exists
            or after.container_id != inspection.container_id
            or named_after.container_id != inspection.container_id
            or after.name != inspection.name
            or named_after.name != inspection.name
            or after.labels != inspection.labels
            or named_after.labels != inspection.labels
            or after.started_at != inspection.started_at
            or named_after.started_at != inspection.started_at
        ):
            raise RouterAdapterOwnershipError("Router lifecycle changed during stop.")
        if any(item.running or item.status != "exited" or item.pid is not None for item in (after, named_after)):
            raise RouterAdapterError(
                f"Owned Router container is still running after Docker stop "
                f"(exit={completed.returncode}): {inspection.name}."
            )

    def stop_owned_port_occupants(
        self,
        contract: RouterRuntimeContract,
        *,
        expected_target: RouterContainerInspection | None = None,
        cancel_checker: Callable[[], bool] | None = None,
        on_stop_failure: Callable[[RouterContainerInspection, bool], None] | None = None,
        require_pair_stopped: bool = False,
    ) -> None:
        self.stop_owned_pair_ports(
            contract.pair,
            expected_target=expected_target,
            cancel_checker=cancel_checker,
            on_stop_failure=on_stop_failure,
            require_pair_stopped=require_pair_stopped,
            protect_legacy_peers=True,
        )

    def stop_owned_pair_ports(
        self,
        pair: RouterPair,
        *,
        expected_target: RouterContainerInspection | None = None,
        cancel_checker: Callable[[], bool] | None = None,
        reject_foreign: bool = True,
        require_ports_free: bool = True,
        on_stop_failure: Callable[[RouterContainerInspection, bool], None] | None = None,
        require_pair_stopped: bool = False,
        protect_legacy_peers: bool = False,
    ) -> tuple[str, ...]:
        """Router pair의 호스트 포트를 비우되 Router 소유 컨테이너만 정지한다.

        준비된 contract가 아직 없는 상황에서도 separate-server 경로가 이전
        프로세스의 Router 컨테이너를 회수할 수 있도록, pair 정보만으로 동작한다.

        ``reject_foreign``이 켜진 Router 경로는 자신이 소유하지 않은 컨테이너가 쥔
        포트를 바인딩하지 않는다. separate-server 경로는 곧 재사용할 자기 컨테이너가
        그 포트를 정당하게 쥐고 있으므로 ``reject_foreign``과
        ``require_ports_free``를 끈다. 그 경로에서 풀어야 하는 것은 Router 잔여물뿐
        이다.
        """

        occupants: dict[str, RouterContainerInspection] = {}
        released: list[str] = []
        for port in (pair.ocr_port, pair.gemma_port):
            for inspection in self._containers_publishing_port(port):
                if occupants.setdefault(inspection.name, inspection) != inspection:
                    raise RouterAdapterOwnershipError("Router changed during port discovery.")
        target = occupants.get(pair.container_name)
        if expected_target is not None and target is not None and target.running and target != expected_target:
            raise RouterAdapterOwnershipError("Router target changed before port cleanup.")
        if require_pair_stopped and target is not None and target.running:
            raise RouterAdapterOwnershipError("Stopped Router changed during port cleanup.")
        if protect_legacy_peers and any(
            item.running and item.name != pair.container_name
            and item.labels.get(ROUTER_PROJECT_LABEL) == ROUTER_PROJECT_NAME
            for item in occupants.values()
        ):
            raise RouterAdapterOwnershipError("A legacy Compose peer holds a Router port.")

        def mark_verified() -> None:
            nonlocal verified
            verified = True

        for inspection in occupants.values():
            if not inspection.running:
                # An exited container does not own a host port. Compose can
                # recreate our own stopped container without mutating it here.
                continue
            if not inspection.owned_by_router():
                if reject_foreign:
                    raise RouterAdapterOwnershipError(
                        "Router port is held by a foreign container; it will not be stopped: "
                        f"{inspection.name}"
                    )
                continue
            # Only a failed stop inherits its own completed ID and name checks.
            verified = False
            try:
                self._stop_inspection(
                    inspection, cancel_checker=cancel_checker, on_verified=mark_verified,
                )
            except BaseException:
                if on_stop_failure is not None:
                    on_stop_failure(inspection, verified)
                raise
            released.append(inspection.name)
        if require_ports_free:
            for port in (pair.ocr_port, pair.gemma_port):
                self._assert_host_port_available(
                    port,
                    cancel_checker=cancel_checker,
                )
        return tuple(released)

    def _assert_host_port_available(
        self,
        port: int,
        *,
        cancel_checker: Callable[[], bool] | None,
        timeout_sec: float | None = None,
    ) -> None:
        """Reject a direct or unowned listener without attempting to stop it.

        Docker's publish filter only identifies Docker containers. A raw
        llama-server or another host process using the same loopback port must
        be surfaced as an ownership error before Compose is allowed to issue a
        generic bind failure. The bind probe is read-only with respect to the
        existing listener: it never connects to or terminates that process.
        """

        deadline = time.monotonic() + max(
            0.0,
            float(
                self._PORT_RELEASE_TIMEOUT_SEC
                if timeout_sec is None
                else timeout_sec
            ),
        )
        last_error: OSError | None = None
        while True:
            self._raise_if_cancelled(
                cancel_checker,
                f"while checking Router port {port} ownership",
            )
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                probe.bind(("127.0.0.1", int(port)))
                return
            except OSError as exc:
                last_error = exc
                if exc.errno not in {errno.EADDRINUSE, errno.EACCES}:
                    raise RouterAdapterError(
                        f"Unable to verify Router port {port} availability: {exc}"
                    ) from exc
            finally:
                probe.close()
            if time.monotonic() >= deadline:
                raise RouterAdapterOwnershipError(
                    "Router port is held by a direct or unowned server; it will not "
                    f"be stopped: 127.0.0.1:{port} ({last_error})"
                )
            time.sleep(self._HEALTH_POLL_SEC)

    def owned_gpu_process_ids(
        self,
        contract: RouterRuntimeContract,
    ) -> frozenset[int]:
        inspection = self._inspect_prepared_container(contract)
        if (
            not inspection.exists
            or not inspection.running
            or (self._stop_target is None and not inspection.owned_by(contract))
        ):
            return frozenset()
        host_completed = run_docker_command(
            ["docker", "top", inspection.container_id, "-eo", "pid"],
            check=False,
        )
        namespace_completed = run_docker_command(
            ["docker", "exec", inspection.container_id, "ps", "-eo", "pid"],
            check=False,
        )

        # Native Docker reports host PIDs through nvidia-smi, whereas Docker
        # Desktop / WSL reports a process PID from the container namespace.
        # Keep both namespaces, but only from the exact product-owned
        # container checked above. A driver PID must still be present in this
        # union before the handoff gate accepts its disappearance.
        pids: set[int] = set()
        for completed in (host_completed, namespace_completed):
            if completed.returncode != 0:
                continue
            for line in (completed.stdout or "").splitlines():
                value = line.strip()
                if not value or not value.isdigit():
                    continue
                pid = int(value)
                if pid > 0:
                    pids.add(pid)
        return frozenset(pids)

    def terminal_gpu_evidence(
        self,
        contract: RouterRuntimeContract,
    ) -> RouterTerminalGpuEvidence | None:
        inspection = self._inspect_prepared_container(contract)
        stale_owned_target = bool(
            self._stop_target is not None
            and self._stop_target.container_id == inspection.container_id
            and inspection.owned_by_router()
            and inspection.labels.get(ROUTER_PAIR_LABEL) == contract.pair.kind.value
        )
        if not inspection.exists:
            return None
        if (
            not (inspection.owned_by(contract) or stale_owned_target)
            or _CONTAINER_ID.fullmatch(inspection.container_id) is None
            or not inspection.started_at
            or (inspection.running and inspection.pid is None)
            or (not inspection.running and (inspection.status != "exited" or inspection.pid is not None))
        ):
            raise RouterAdapterOwnershipError("Router terminal GPU lifecycle is unproven.")

        # Windows/WSL Docker PID는 같은 숫자의 driver PID와 비교하지 않는다.
        pid_namespace_hidden = bool(os.name == "nt" or os.environ.get("WSL_INTEROP"))
        host_processes = frozenset()
        container_processes = None
        snapshot = {}
        if inspection.running:
            try:
                if not pid_namespace_hidden:
                    host_processes = self._container_process_ids(inspection, host=True)
                container_processes = self._container_process_ids(inspection, host=False)
                snapshot = self.gpu_snapshot(contract)
            except RouterAdapterOwnershipError:
                raise
            except Exception:
                pass
        gpu = snapshot.get("driver")
        primary = gpu.get("primary") if isinstance(gpu, Mapping) else None
        gpu_uuid = str(primary.get("uuid") or "").strip() if isinstance(primary, Mapping) else ""
        ids, source = router_gpu_process_set(snapshot, gpu_uuid=gpu_uuid)
        # An unavailable process list or an unmatched PID is not an empty worker set.
        namespace = (
            container_processes if pid_namespace_hidden or source == "router-worker-dxg" else host_processes
        )
        process_evidence_available = bool(
            ids is not None
            and host_processes is not None
            and container_processes is not None
            and ids.issubset(namespace)
            and (ids or source == "router-worker-dxg")
        )
        proven_ids = ids if process_evidence_available and ids else frozenset()
        driver_ids = proven_ids if source == "driver" else frozenset()
        worker_ids = proven_ids if source == "router-worker-dxg" else frozenset()
        current = self._inspect_prepared_container(contract)
        if (
            current.container_id != inspection.container_id
            or current.started_at != inspection.started_at
            or current.running != inspection.running
            or current.name != inspection.name
            or current.labels != inspection.labels
            or current.pid != inspection.pid
        ):
            raise RouterAdapterOwnershipError("Router terminal lifecycle changed during sampling.")
        return RouterTerminalGpuEvidence(
            container_id=inspection.container_id,
            started_at=inspection.started_at,
            container_pid=inspection.pid,
            ownership_labels=dict(inspection.labels),
            pid_namespace_hidden=pid_namespace_hidden,
            host_process_ids=driver_ids if not pid_namespace_hidden else frozenset(),
            container_process_ids=container_processes or frozenset(),
            driver_process_ids=driver_ids,
            worker_process_ids=worker_ids,
            gpu_uuid=gpu_uuid,
            process_evidence_available=process_evidence_available,
        )

    def verify_terminal_stop(
        self,
        contract: RouterRuntimeContract,
        evidence: RouterTerminalGpuEvidence,
        *,
        require_stopped: bool,
    ) -> None:
        if (
            not isinstance(evidence, RouterTerminalGpuEvidence)
            or _CONTAINER_ID.fullmatch(evidence.container_id) is None
            or not evidence.started_at
        ):
            raise RouterAdapterOwnershipError("Router terminal stop evidence is invalid.")
        by_id = self._inspect_container(evidence.container_id)
        by_name = self._inspect_container(contract.pair.container_name)
        for inspection in (by_id, by_name):
            stale_owned_target = bool(
                self._stop_target is not None
                and self._stop_target.container_id == evidence.container_id
                and dict(self._stop_target.labels) == dict(evidence.ownership_labels)
                and inspection.owned_by_router()
                and inspection.labels.get(ROUTER_PAIR_LABEL) == contract.pair.kind.value
            )
            if (
                not inspection.exists
                or inspection.container_id != evidence.container_id
                or inspection.name != contract.pair.container_name
                or inspection.started_at != evidence.started_at
                or (inspection.running and inspection.pid != evidence.container_pid)
                or inspection.running != by_id.running
                or inspection.pid != by_id.pid
                or inspection.status != by_id.status
                or dict(inspection.labels) != dict(evidence.ownership_labels)
                or not (inspection.owned_by(contract) or stale_owned_target)
            ):
                raise RouterAdapterOwnershipError("Router terminal container lifecycle changed.")
        if require_stopped:
            if by_id.running or by_id.status != "exited" or by_id.pid is not None:
                raise RouterAdapterError("Router terminal container stop is unproven.")
            stopped_inspection = by_id
            if not by_id.owned_by(contract):
                stopped_inspection = replace(
                    by_id,
                    labels={
                        **by_id.labels,
                        ROUTER_FINGERPRINT_LABEL: contract.fingerprint,
                    },
                )
            self._assert_container_contract(stopped_inspection, contract, stopped=True)
        elif by_id.running:
            if by_id.status != "running" or by_id.pid is None:
                raise RouterAdapterOwnershipError("Router terminal container state is malformed.")
        elif by_id.status != "exited" or by_id.pid is not None:
            raise RouterAdapterOwnershipError("Router terminal container state is malformed.")

    @staticmethod
    def _container_process_ids(
        inspection: RouterContainerInspection,
        *,
        host: bool,
    ) -> frozenset[int] | None:
        completed = run_docker_command(
            [
                "docker",
                "top" if host else "exec",
                inspection.container_id,
                "-eo" if host else "ps",
                "pid" if host else "-eo",
                *([] if host else ["pid"]),
            ],
            check=False,
        )
        if completed.returncode != 0:
            return None
        values: set[int] = set()
        for line in (completed.stdout or "").splitlines():
            value = line.strip()
            if not value or value.lower() == "pid":
                continue
            if not value.isdigit() or int(value) <= 0:
                return None
            values.add(int(value))
        return frozenset(values)

    def gpu_snapshot(self, contract: RouterRuntimeContract) -> dict[str, Any]:
        """Sample GPU totals and PIDs from the exact owned container namespace.

        On Docker Desktop/WSL, the host driver can expose a different PID
        namespace or no active-compute PID at all. When NVML has no PID, the
        verified Router container is inspected for an exact model child with
        an open ``/dev/dxg`` handle instead.
        """

        inspection = self._inspect_prepared_container(contract)
        if (
            not inspection.exists
            or not inspection.running
            or (self._stop_target is None and not inspection.owned_by(contract))
        ):
            return self._unavailable_gpu_snapshot("owned-router-container-unavailable")

        gpu = run_docker_command(
            [
                "docker",
                "exec",
                inspection.container_id,
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
        )
        processes = run_docker_command(
            [
                "docker",
                "exec",
                inspection.container_id,
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,process_name,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
        )
        if gpu.returncode != 0:
            return self._unavailable_gpu_snapshot("owned-router-nvidia-smi-failed")
        rows = self._parse_nvidia_gpu_rows(gpu.stdout or "")
        process_table = parse_router_gpu_compute_processes(processes.returncode == 0, processes.stdout or "")
        worker_processes = (
            self._router_worker_processes(
                inspection,
                contract,
                gpu_rows=rows,
            )
            if process_table["query_available"] and not process_table["rows"]
            else {
                "query_available": False,
                "rows": [],
                "source": "owned-router-container-proc",
                "reason": "nvml-active-process-visible" if process_table["query_available"] else "nvml-query-failed",
            }
        )
        return {
            "sampled_at": time.time(),
            "process": {"available": False, "reason": "router-container-driver-view"},
            "driver": {
                "available": bool(rows),
                "gpu_count": len(rows),
                "gpus": rows,
                "primary": rows[0] if rows else None,
                "sampled_at": time.time(),
                "source": "owned-router-container",
            },
            "driver_process": {
                "query_available": False,
                "available": False,
                "rows": [],
                "selected": None,
                "reason": "router-container-driver-view",
            },
            "driver_processes": {
                **process_table,
                "source": "owned-router-container",
            },
            "router_worker_processes": worker_processes,
        }

    @staticmethod
    def _unavailable_gpu_snapshot(reason: str) -> dict[str, Any]:
        return {
            "sampled_at": time.time(),
            "process": {"available": False, "reason": reason},
            "driver": {
                "available": False,
                "gpu_count": 0,
                "gpus": [],
                "primary": None,
                "source": "owned-router-container",
            },
            "driver_process": {
                "query_available": False,
                "available": False,
                "rows": [],
                "selected": None,
                "reason": reason,
            },
            "driver_processes": {
                "query_available": False,
                "rows": [],
                "gpu_uuids": [],
                "source": "owned-router-container",
            },
            "router_worker_processes": {
                "query_available": False,
                "rows": [],
                "source": "owned-router-container-proc",
                "reason": reason,
            },
        }

    def _router_worker_processes(
        self,
        inspection: RouterContainerInspection,
        contract: RouterRuntimeContract,
        *,
        gpu_rows: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Return exact model workers with an open WSL GPU device handle.

        WSL's NVML compatibility layer can expose total GPU memory while
        returning no active-compute PIDs.  Never infer an empty PID set from
        that limitation: inspect only the already verified owned container,
        require a single visible GPU, an exact configured alias/model command,
        and an open ``/dev/dxg`` descriptor on the child process.
        """

        if len(gpu_rows) != 1:
            return {
                "query_available": False,
                "rows": [],
                "source": "owned-router-container-proc",
                "reason": "router-worker-fallback-requires-one-visible-gpu",
            }
        gpu_uuid = str(gpu_rows[0].get("uuid") or "").strip()
        if not gpu_uuid:
            return {
                "query_available": False,
                "rows": [],
                "source": "owned-router-container-proc",
                "reason": "router-worker-fallback-missing-gpu-uuid",
            }
        listing = run_docker_command(
            [
                "docker",
                "exec",
                inspection.container_id,
                "ps",
                "-eo",
                "pid=,args=",
            ],
            check=False,
        )
        if listing.returncode != 0:
            return {
                "query_available": False,
                "rows": [],
                "source": "owned-router-container-proc",
                "reason": "router-worker-process-list-failed",
            }

        expected_models = {
            contract.ocr_model.alias: contract.ocr_model,
            contract.gemma_model.alias: contract.gemma_model,
        }
        workers: list[dict[str, Any]] = []
        for raw_line in (listing.stdout or "").splitlines():
            if not raw_line.strip():
                continue
            parts = raw_line.strip().split(maxsplit=1)
            if len(parts) != 2 or not parts[0].isdecimal() or int(parts[0]) <= 0:
                return {
                    "query_available": False,
                    "rows": [],
                    "source": "owned-router-container-proc",
                    "reason": "router-worker-process-list-invalid",
                }
            pid = int(parts[0])
            if pid == 1:
                continue
            command = parts[1]
            try:
                arguments = shlex.split(command)
            except ValueError:
                continue
            alias = self._command_option(arguments, "--alias")
            model_path = self._command_option(arguments, "--model")
            material = expected_models.get(alias or "")
            if material is None or not model_path:
                continue
            if Path(model_path).name != Path(material.model_file).name:
                continue
            device_nodes = self._process_gpu_device_nodes(inspection.container_id, pid)
            if device_nodes is None:
                return {
                    "query_available": False,
                    "rows": [],
                    "source": "owned-router-container-proc",
                    "reason": "router-worker-device-fd-inspection-failed",
                }
            workers.append(
                {
                    "pid": pid,
                    "gpu_uuid": gpu_uuid,
                    "model_alias": alias,
                    "model_file": Path(material.model_file).name,
                    "gpu_device_attached": "/dev/dxg" in device_nodes,
                    "device_nodes": sorted(device_nodes),
                }
            )
        return {
            "query_available": True,
            "rows": workers,
            "source": "owned-router-container-proc",
            "reason": "",
        }

    @staticmethod
    def _command_option(arguments: Sequence[str], option: str) -> str:
        try:
            index = list(arguments).index(option)
        except ValueError:
            return ""
        if index + 1 >= len(arguments):
            return ""
        return str(arguments[index + 1] or "").strip()

    @staticmethod
    def _process_gpu_device_nodes(
        container_name: str,
        pid: int,
    ) -> set[str] | None:
        completed = run_docker_command(
            [
                "docker",
                "exec",
                container_name,
                "sh",
                "-lc",
                f"for fd in /proc/{int(pid)}/fd/*; do readlink \"$fd\" 2>/dev/null || true; done",
            ],
            check=False,
        )
        if completed.returncode != 0:
            return None
        return {
            line.strip()
            for line in (completed.stdout or "").splitlines()
            if line.strip().startswith("/dev/")
        }

    @staticmethod
    def _parse_nvidia_gpu_rows(output: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for raw_line in output.splitlines():
            parts = [part.strip() for part in raw_line.split(",")]
            if len(parts) < 7:
                continue
            try:
                rows.append(
                    {
                        "index": int(parts[0]),
                        "uuid": parts[1],
                        "name": parts[2],
                        "memory_total_mb": int(parts[3]),
                        "memory_used_mb": int(parts[4]),
                        "memory_free_mb": int(parts[5]),
                        "gpu_util_percent": int(parts[6]),
                        "memory_util_percent": int(parts[7]) if len(parts) > 7 else None,
                    }
                )
            except ValueError:
                continue
        return rows

    def _compose_environment_for_spec(
        self,
        spec: RouterRuntimeSpec,
        *,
        fingerprint: str,
        preset_sha256: str,
    ) -> dict[str, str]:
        return {
            "LLAMA_ROUTER_IMAGE": spec.image_ref,
            "LLAMA_ROUTER_FINGERPRINT": fingerprint,
            "LLAMA_ROUTER_PRESET_SHA256": preset_sha256,
            "PADDLEOCR_ROUTER_MODEL_VOLUME": spec.ocr_model.volume_name,
            "GEMMA_ROUTER_MODEL_VOLUME": spec.gemma_model.volume_name,
            "PADDLEOCR_ROUTER_READY_MANIFEST_SHA256": (
                spec.ocr_model.ready_manifest_sha256
            ),
            "GEMMA_ROUTER_READY_MANIFEST_SHA256": (
                spec.gemma_model.ready_manifest_sha256
            ),
            "PADDLEOCR_ROUTER_MODEL_SHA256": spec.ocr_model.model_sha256,
            "PADDLEOCR_ROUTER_MMPROJ_SHA256": spec.ocr_model.mmproj_sha256,
            "GEMMA_ROUTER_MODEL_SHA256": spec.gemma_model.model_sha256,
        }

    def _inspect_image(
        self,
        image_ref: str,
        *,
        cancel_checker: Callable[[], bool] | None,
    ) -> Mapping[str, Any]:
        completed = run_docker_command(
            ["docker", "image", "inspect", image_ref],
            check=False,
            cancel_checker=cancel_checker,
        )
        if completed.returncode != 0:
            detail = ((completed.stderr or "") + "\n" + (completed.stdout or "")).strip()
            raise RouterAdapterError(f"Unable to inspect Router image {image_ref}.\n{detail}".rstrip())
        try:
            payload = json.loads(completed.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise RouterAdapterError("Docker returned invalid Router image inspection JSON.") from exc
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], Mapping):
            raise RouterAdapterError("Docker returned no Router image inspection object.")
        return payload[0]

    def _resolved_compose_config(
        self,
        pair: RouterPair,
        *,
        project: str,
        environment: Mapping[str, str],
        cancel_checker: Callable[[], bool] | None,
    ) -> Mapping[str, Any]:
        command = [
            *self._resolve_compose_command(cancel_checker=cancel_checker),
            "--project-name",
            project,
            "-f",
            str(pair.compose_file),
            "config",
            "--format",
            "json",
        ]
        completed = run_docker_command(
            command,
            cwd=pair.compose_file.parent,
            env=self._merged_environment(environment),
            check=False,
            cancel_checker=cancel_checker,
        )
        if completed.returncode != 0:
            detail = ((completed.stderr or "") + "\n" + (completed.stdout or "")).strip()
            raise RouterAdapterError(f"Router Compose config failed: {detail}")
        try:
            payload = json.loads(completed.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise RouterAdapterError("Docker Compose did not return JSON configuration.") from exc
        if not isinstance(payload, Mapping) or payload.get("name") != project:
            raise RouterAdapterError("Docker Compose configuration did not match the expected project.")
        return copy.deepcopy(payload)

    def _run_compose(
        self,
        pair: RouterPair,
        args: Sequence[str],
        *,
        project: str,
        environment: Mapping[str, str],
        cancel_checker: Callable[[], bool] | None,
    ) -> None:
        command = [
            *self._resolve_compose_command(cancel_checker=cancel_checker),
            "--project-name",
            project,
            "-f",
            str(pair.compose_file),
            *args,
        ]
        completed = run_docker_command(
            command,
            cwd=pair.compose_file.parent,
            env=self._merged_environment(environment),
            check=False,
            cancel_checker=cancel_checker,
        )
        if completed.returncode != 0:
            detail = ((completed.stderr or "") + "\n" + (completed.stdout or "")).strip()
            raise RouterAdapterError(f"Router Docker Compose {' '.join(args)} failed: {detail}")

    def _resolve_compose_command(
        self,
        *,
        cancel_checker: Callable[[], bool] | None,
    ) -> tuple[str, ...]:
        if self._compose_command is None:
            self._compose_command = resolve_docker_compose_command(
                cancel_checker=cancel_checker,
            )
        return self._compose_command

    @staticmethod
    def _merged_environment(values: Mapping[str, str]) -> dict[str, str]:
        merged = dict(os.environ)
        merged.update({str(key): str(value) for key, value in values.items()})
        return merged

    @staticmethod
    def _select_repo_digest(image: Mapping[str, Any]) -> str:
        digests = image.get("RepoDigests")
        if not isinstance(digests, list):
            return ""
        for value in digests:
            text = str(value or "").strip()
            if text.startswith("ghcr.io/ggml-org/llama.cpp@sha256:"):
                return text
        for value in digests:
            text = str(value or "").strip()
            if "@sha256:" in text:
                return text
        return ""

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return __import__("hashlib").sha256(path.read_bytes()).hexdigest()

    @staticmethod
    def _normalize_dynamic_values(value: Any, *, dynamic_values: set[str]) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): DockerRouterCommandAdapter._normalize_dynamic_values(
                    item,
                    dynamic_values=dynamic_values,
                )
                for key, item in sorted(value.items(), key=lambda item: str(item[0]))
            }
        if isinstance(value, list):
            return [
                DockerRouterCommandAdapter._normalize_dynamic_values(
                    item,
                    dynamic_values=dynamic_values,
                )
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                DockerRouterCommandAdapter._normalize_dynamic_values(
                    item,
                    dynamic_values=dynamic_values,
                )
                for item in value
            )
        text = str(value) if value is not None else value
        if isinstance(text, str) and text in dynamic_values:
            return "<router-dynamic>"
        return value

    @staticmethod
    def _service_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
        services = config.get("services")
        if not isinstance(services, Mapping):
            raise RouterAdapterError("Router Compose config omitted services.")
        service = services.get(ROUTER_SERVICE_NAME)
        if not isinstance(service, Mapping):
            raise RouterAdapterError(
                f"Router Compose config omitted {ROUTER_SERVICE_NAME!r} service."
            )
        return service

    @classmethod
    def _assert_resolved_compose_contract(
        cls,
        spec: RouterRuntimeSpec,
        config: Mapping[str, Any],
    ) -> None:
        """Reject a resolved Compose file that weakens the Router contract.

        The full resolved configuration is fingerprinted, but a fingerprint
        alone would merely record an unsafe edit such as a writable model
        mount.  These assertions make the product's two-port, read-only,
        one-GPU deployment a fail-closed precondition.
        """

        pair = spec.pair
        service = cls._service_config(config)
        if set(config["services"]) != {ROUTER_SERVICE_NAME} or service.get("container_name") != pair.container_name:
            raise RouterAdapterError("Router Compose must select only the exact named service.")
        labels = service.get("labels")
        if not isinstance(labels, Mapping) or (
            str(labels.get(ROUTER_OWNER_LABEL, "")) != ROUTER_OWNER_VALUE
            or str(labels.get(ROUTER_PAIR_LABEL, "")) != pair.kind.value
        ):
            raise RouterAdapterError(
                "Router Compose ownership labels do not match the selected pair."
            )

        ports = service.get("ports")
        if not isinstance(ports, list):
            raise RouterAdapterError("Router Compose ports are missing.")
        expected_ports = {
            ("127.0.0.1", str(pair.ocr_port), "8080", "tcp"),
            ("127.0.0.1", str(pair.gemma_port), "8080", "tcp"),
        }
        actual_ports: set[tuple[str, str, str, str]] = set()
        for entry in ports:
            if not isinstance(entry, Mapping):
                raise RouterAdapterError("Router Compose ports contain an invalid entry.")
            actual_ports.add(
                (
                    str(entry.get("host_ip") or ""),
                    str(entry.get("published") or ""),
                    str(entry.get("target") or ""),
                    str(entry.get("protocol") or "tcp").lower(),
                )
            )
        if actual_ports != expected_ports:
            raise RouterAdapterError(
                "Router Compose must publish only the exact localhost OCR and Gemma ports."
            )

        volumes = service.get("volumes")
        if not isinstance(volumes, list):
            raise RouterAdapterError("Router Compose model mounts are missing.")
        expected_mounts = {
            "/models/ocr": "paddleocr-router-models",
            "/models/gemma": "gemma-router-models",
            "/router/models.ini": None,
        }
        actual_mounts: dict[str, Mapping[str, Any]] = {}
        for entry in volumes:
            if not isinstance(entry, Mapping):
                raise RouterAdapterError("Router Compose mounts contain an invalid entry.")
            target = str(entry.get("target") or "")
            if not target or target in actual_mounts:
                raise RouterAdapterError("Router Compose mounts have an invalid target.")
            actual_mounts[target] = entry
        if set(actual_mounts) != set(expected_mounts):
            raise RouterAdapterError(
                "Router Compose must mount only OCR, Gemma, and preset files."
            )
        for target, expected_source in expected_mounts.items():
            mount = actual_mounts[target]
            if not bool(mount.get("read_only")):
                raise RouterAdapterError(
                    f"Router Compose mount must be read-only: {target}"
                )
            if expected_source is not None and str(mount.get("source") or "") != expected_source:
                raise RouterAdapterError(
                    f"Router Compose model mount source changed: {target}"
                )

        declared_volumes = config.get("volumes")
        if not isinstance(declared_volumes, Mapping):
            raise RouterAdapterError("Router Compose external volumes are missing.")
        for logical_name, expected_name in (
            ("paddleocr-router-models", spec.ocr_model.volume_name),
            ("gemma-router-models", spec.gemma_model.volume_name),
        ):
            declaration = declared_volumes.get(logical_name)
            if not isinstance(declaration, Mapping) or not bool(
                declaration.get("external")
            ) or str(declaration.get("name") or "") != expected_name:
                raise RouterAdapterError(
                    f"Router Compose external volume contract changed: {logical_name}"
                )

        environment = cls._service_environment(service)
        capabilities = {
            value.strip()
            for value in str(environment.get("NVIDIA_DRIVER_CAPABILITIES") or "").split(",")
            if value.strip()
        }
        if (
            str(environment.get("NVIDIA_VISIBLE_DEVICES") or "") != "all"
            or not {"compute", "utility"}.issubset(capabilities)
            or not service.get("gpus")
        ):
            raise RouterAdapterError(
                "Router Compose GPU device mapping does not satisfy the product contract."
            )

    @staticmethod
    def _service_environment(service: Mapping[str, Any]) -> dict[str, str]:
        environment = service.get("environment")
        if isinstance(environment, Mapping):
            return {
                str(key): str(value)
                for key, value in sorted(environment.items(), key=lambda item: str(item[0]))
            }
        if isinstance(environment, list):
            values: dict[str, str] = {}
            for entry in environment:
                key, separator, value = str(entry).partition("=")
                if key and separator:
                    values[key] = value
            return dict(sorted(values.items()))
        return {}

    @staticmethod
    def _service_ports(service: Mapping[str, Any]) -> Mapping[str, Any]:
        return copy.deepcopy(service.get("ports") or [])

    @staticmethod
    def _service_volumes(service: Mapping[str, Any]) -> Mapping[str, Any]:
        return copy.deepcopy(service.get("volumes") or [])

    @staticmethod
    def _service_devices(service: Mapping[str, Any]) -> Mapping[str, Any]:
        return {
            "gpus": copy.deepcopy(service.get("gpus")),
            "deploy": copy.deepcopy(service.get("deploy") or {}),
            "runtime": copy.deepcopy(service.get("runtime")),
        }

    @staticmethod
    def _string_tuple(value: Any) -> tuple[str, ...]:
        if isinstance(value, str):
            return (value,)
        if not isinstance(value, (list, tuple)):
            return ()
        return tuple(str(item) for item in value)

    def _inspect_prepared_container(
        self, contract: RouterRuntimeContract,
    ) -> RouterContainerInspection:
        if self._prepare_fingerprint not in (None, contract.fingerprint):
            raise RouterAdapterOwnershipError("Router prepare contract changed.")
        target = self._stop_target
        reference = target.container_id if target is not None else self._reuse_container_id
        if reference is not None:
            inspection = self._inspect_container(reference)
            if inspection.exists and (
                target is None
                or inspection.container_id != target.container_id
                or inspection.name != target.name
                or inspection.labels != target.labels
                or inspection.started_at != target.started_at
                or (inspection.running and (
                    not target.running
                    or inspection.pid != target.pid
                    or inspection.ports != target.ports
                    or inspection.configured_ports != target.configured_ports
                ))
            ):
                raise RouterAdapterOwnershipError("Router stop target lifecycle changed.")
            return inspection

        inspection = self._inspect_container(contract.pair.container_name)
        if self._pre_start_container_id is not None and inspection.exists:
            # Compose가 실패한 뒤에는 이전 객체나 다른 소유자의 객체를 넘겨받지 않는다.
            if inspection.container_id == self._pre_start_container_id:
                if inspection.running:
                    raise RouterAdapterOwnershipError("Previous Router container is still running.")
            elif inspection.owned_by(contract):
                self._stop_target = inspection
            else:
                raise RouterAdapterOwnershipError("Router startup target ownership changed.")
        return inspection

    def _inspect_container(self, reference: str) -> RouterContainerInspection:
        completed = run_docker_command(
            ["docker", "container", "inspect", reference],
            check=False,
        )
        if completed.returncode != 0:
            detail = (completed.stderr or "").strip()
            detail = detail.removeprefix("Error response from daemon: ").removeprefix("Error: ")
            if (
                detail not in (f"No such container: {reference}", f"No such object: {reference}")
                or (completed.stdout or "").strip() not in ("", "[]")
            ):
                raise RouterAdapterError(f"Docker could not inspect Router container {reference}.")
            return RouterContainerInspection(
                name=reference,
                exists=False,
                running=False,
                image="",
                image_id="",
                labels={},
                command=(),
                entrypoint=(),
                ports={},
                mounts=(),
                device_requests=(),
                pid=None,
                container_id="",
            )
        try:
            payload = json.loads(completed.stdout or "[]")
        except json.JSONDecodeError as exc:
            raise RouterAdapterError("Docker returned invalid Router container inspection JSON.") from exc
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], Mapping):
            raise RouterAdapterError(f"Docker returned no container inspection for {reference}.")
        item = payload[0]
        config = item.get("Config") if isinstance(item.get("Config"), Mapping) else {}
        state = item.get("State")
        container_id = item.get("Id")
        name = item.get("Name")
        if (
            not isinstance(container_id, str)
            or _CONTAINER_ID.fullmatch(container_id) is None
            or not isinstance(name, str)
            or not name.startswith("/")
            or reference != (container_id if _CONTAINER_ID.fullmatch(reference) else name[1:])
            or not isinstance(state, Mapping)
            or not isinstance(state.get("Running"), bool)
            or state.get("Restarting") is True
        ):
            raise RouterAdapterError(f"Docker returned invalid container state for {reference}.")
        host_config = (
            item.get("HostConfig") if isinstance(item.get("HostConfig"), Mapping) else {}
        )
        labels = config.get("Labels") if isinstance(config.get("Labels"), Mapping) else {}
        network = (
            item.get("NetworkSettings")
            if isinstance(item.get("NetworkSettings"), Mapping)
            else {}
        )
        mounts = item.get("Mounts") if isinstance(item.get("Mounts"), list) else []
        requests_ = (
            host_config.get("DeviceRequests")
            if isinstance(host_config.get("DeviceRequests"), list)
            else []
        )
        raw_pid = state.get("Pid")
        try:
            pid = int(raw_pid) if int(raw_pid) > 0 else None
        except (TypeError, ValueError):
            pid = None
        return RouterContainerInspection(
            name=name[1:],
            exists=True,
            running=state["Running"],
            image=str(config.get("Image") or ""),
            image_id=str(item.get("Image") or ""),
            labels={str(key): str(value) for key, value in labels.items()},
            command=self._string_tuple(config.get("Cmd")),
            entrypoint=self._string_tuple(config.get("Entrypoint")),
            ports=copy.deepcopy(network.get("Ports") or {}),
            mounts=tuple(
                copy.deepcopy(value) for value in mounts if isinstance(value, Mapping)
            ),
            device_requests=tuple(
                copy.deepcopy(value) for value in requests_ if isinstance(value, Mapping)
            ),
            pid=pid,
            container_id=container_id,
            status=state["Status"] if isinstance(state.get("Status"), str) else "",
            started_at=state["StartedAt"] if isinstance(state.get("StartedAt"), str) else "",
            configured_ports=copy.deepcopy(host_config.get("PortBindings") or {}),
        )

    def _assert_container_contract(
        self,
        inspection: RouterContainerInspection,
        contract: RouterRuntimeContract,
        *,
        stopped: bool = False,
    ) -> None:
        if not inspection.exists or (not stopped and not inspection.running):
            raise RouterAdapterError(
                f"Router container did not start: {contract.pair.container_name}"
            )
        if not inspection.owned_by(contract):
            raise RouterAdapterOwnershipError(
                f"Router container ownership labels do not match: {contract.pair.container_name}"
            )
        if canonical_sha256(inspection.command) != contract.command_sha256:
            raise RouterAdapterError(
                "Router container command SHA does not match the fingerprinted command."
            )
        if inspection.image_id and inspection.image_id != contract.image_id:
            raise RouterAdapterError(
                "Router container image ID does not match the fingerprinted image."
            )
        if tuple(inspection.entrypoint) != tuple(contract.entrypoint):
            raise RouterAdapterError(
                "Router container entrypoint does not match the fingerprinted image."
            )

        expected_ports = {
            ("8080/tcp", "127.0.0.1", str(contract.pair.ocr_port)),
            ("8080/tcp", "127.0.0.1", str(contract.pair.gemma_port)),
        }
        actual_ports: set[tuple[str, str, str]] = set()
        ports = (inspection.configured_ports or {}) if stopped else inspection.ports
        if stopped and (
            not isinstance(ports, Mapping)
            or set(ports) != {"8080/tcp"}
            or not isinstance(ports["8080/tcp"], list)
            or len(ports["8080/tcp"]) != 2
        ):
            raise RouterAdapterError("Stopped Router port bindings are not exact.")
        for container_port, bindings in ports.items():
            if not isinstance(bindings, list):
                continue
            for binding in bindings:
                if not isinstance(binding, Mapping):
                    continue
                actual_ports.add(
                    (
                        str(container_port),
                        str(binding.get("HostIp") or ""),
                        str(binding.get("HostPort") or ""),
                    )
                )
        if actual_ports != expected_ports:
            raise RouterAdapterError(
                "Router container port bindings do not match the exact localhost contract."
            )

        expected_volume_names = {
            "/models/ocr": contract.ocr_model.volume_name,
            "/models/gemma": contract.gemma_model.volume_name,
        }
        expected_targets = set(expected_volume_names) | {"/router/models.ini"}
        actual_mounts: dict[str, Mapping[str, Any]] = {}
        for mount in inspection.mounts:
            target = str(mount.get("Destination") or "")
            if not target or target in actual_mounts:
                raise RouterAdapterError("Router container mount inspection is ambiguous.")
            actual_mounts[target] = mount
        if set(actual_mounts) != expected_targets:
            raise RouterAdapterError(
                "Router container mounts do not match the read-only model contract."
            )
        for target, volume_name in expected_volume_names.items():
            mount = actual_mounts[target]
            if (
                str(mount.get("Type") or "") != "volume"
                or str(mount.get("Name") or "") != volume_name
                or bool(mount.get("RW", True))
            ):
                raise RouterAdapterError(
                    f"Router model mount does not match the read-only contract: {target}"
                )
        preset_mount = actual_mounts["/router/models.ini"]
        if (
            str(preset_mount.get("Type") or "") != "bind"
            or Path(str(preset_mount.get("Source") or "")).name
            != contract.pair.preset_file.name
            or bool(preset_mount.get("RW", True))
        ):
            raise RouterAdapterError(
                "Router preset mount does not match the read-only contract."
            )
        if stopped:
            source = str(preset_mount.get("Source") or "").replace("\\", "/")
            if os.name == "nt" and source.startswith("/run/desktop/mnt/host/"):
                drive, _, relative = source.removeprefix("/run/desktop/mnt/host/").partition("/")
                if len(drive) == 1 and drive.isascii() and drive.isalpha() and relative:
                    source = f"{drive}:/{relative}"
            source_path = Path(source)
            expected_preset = contract.pair.preset_file
            if (
                not source_path.is_absolute()
                or source_path.resolve() != expected_preset.resolve()
                or self._file_sha256(expected_preset) != contract.preset_sha256
            ):
                raise RouterAdapterError("Stopped Router preset cannot be bound to the exact contract.")

        has_gpu_request = False
        for request in inspection.device_requests:
            capabilities = request.get("Capabilities")
            if not isinstance(capabilities, list):
                continue
            if any(
                isinstance(group, list)
                and "gpu" in {str(value).lower() for value in group}
                for group in capabilities
            ):
                has_gpu_request = True
                break
        if not has_gpu_request:
            raise RouterAdapterError(
                "Router container does not expose the required GPU device request."
            )

    def _containers_publishing_port(self, port: int) -> tuple[RouterContainerInspection, ...]:
        completed = run_docker_command(
            [
                "docker",
                "ps",
                "--all",
                "--no-trunc",
                "--filter",
                f"publish={int(port)}",
                "--format",
                "{{.ID}} {{.Names}}",
            ],
            check=False,
        )
        if completed.returncode != 0:
            raise RouterAdapterError(f"Unable to inspect Docker port {port} ownership.")
        occupants = []
        for line in (completed.stdout or "").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2 or not _CONTAINER_ID.fullmatch(fields[0]):
                raise RouterAdapterOwnershipError("Router port discovery returned an invalid identity.")
            container_id, name = fields
            item = self._inspect_container(container_id)
            if not item.exists or item.container_id != container_id or item.name != name:
                raise RouterAdapterOwnershipError("Router port owner changed during discovery.")
            if item.running and item.owned_by_router():
                bindings = item.ports.get("8080/tcp") if isinstance(item.ports, Mapping) else None
                if not isinstance(bindings, list) or not any(
                    isinstance(binding, Mapping)
                    and binding.get("HostIp") == "127.0.0.1"
                    and binding.get("HostPort") == str(port)
                    for binding in bindings
                ):
                    raise RouterAdapterOwnershipError("Router does not publish the discovered host port.")
            occupants.append(item)
        return tuple(occupants)

    def _wait_for_health(
        self,
        pair: RouterPair,
        *,
        cancel_checker: Callable[[], bool] | None,
        timeout_sec: float = 120.0,
    ) -> None:
        deadline = time.monotonic() + max(1.0, float(timeout_sec))
        last_error = ""
        while time.monotonic() < deadline:
            self._raise_if_cancelled(cancel_checker, "while waiting for Router health")
            try:
                response = self._session.get(
                    f"{pair.router_base_url}/health",
                    timeout=5.0,
                )
                if response.status_code == 200:
                    return
                last_error = f"HTTP {response.status_code}"
            except requests.RequestException as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(self._HEALTH_POLL_SEC)
        raise RouterAdapterError(
            f"Router health did not become ready at {pair.router_base_url}/health: {last_error}"
        )

    def _request_payload(
        self,
        method: str,
        url: str,
        *,
        json_payload: Mapping[str, Any] | None = None,
        timeout_sec: float,
    ) -> Any:
        normalized_method = str(method or "").upper()
        attempts = 2 if normalized_method == "GET" else 1
        response: requests.Response | None = None
        last_error: requests.RequestException | None = None
        for attempt_index in range(attempts):
            try:
                response = self._session.request(
                    normalized_method,
                    url,
                    json=dict(json_payload) if json_payload is not None else None,
                    timeout=max(0.1, float(timeout_sec)),
                )
                break
            except requests.RequestException as exc:
                last_error = exc
                if attempt_index + 1 >= attempts:
                    raise RouterAdapterError(
                        f"Router request failed: {normalized_method} {url}"
                    ) from exc
                # llama.cpp may close an idle keep-alive socket as a child
                # model exits. Retrying a read on a fresh connection is safe;
                # POST load/unload commands deliberately never get retried.
                try:
                    self._session.close()
                except Exception:
                    pass
        if response is None:
            raise RouterAdapterError(
                f"Router request failed: {normalized_method} {url}"
            ) from last_error
        if response.status_code < 200 or response.status_code >= 300:
            detail = response.text.strip()
            raise RouterAdapterError(
                f"Router request failed: {normalized_method} {url} HTTP {response.status_code}: {detail}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise RouterAdapterError(
                f"Router returned invalid JSON: {normalized_method} {url}"
            ) from exc

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        json_payload: Mapping[str, Any] | None = None,
        timeout_sec: float,
    ) -> dict[str, Any]:
        payload = self._request_payload(
            method,
            url,
            json_payload=json_payload,
            timeout_sec=timeout_sec,
        )
        if not isinstance(payload, dict):
            raise RouterAdapterError(f"Router returned a non-object JSON payload: {method} {url}")
        return payload

    @staticmethod
    def _slots_list(payload: Any) -> list[Mapping[str, Any]]:
        if isinstance(payload, Mapping):
            candidate: Any = payload.get("slots")
            if candidate is None:
                candidate = payload.get("data")
        else:
            candidate = payload
        if not isinstance(candidate, list):
            raise RouterAdapterError("Router slots API did not return a slot list.")
        slots: list[Mapping[str, Any]] = []
        for entry in candidate:
            if not isinstance(entry, Mapping):
                raise RouterAdapterError("Router slots API returned a non-object slot entry.")
            slots.append(entry)
        return slots

    @staticmethod
    def _raise_if_cancelled(
        cancel_checker: Callable[[], bool] | None,
        when: str,
    ) -> None:
        if callable(cancel_checker):
            try:
                cancelled = bool(cancel_checker())
            except Exception:
                cancelled = True
            if cancelled:
                raise OperationCancelledError(f"Router operation cancelled {when}.")
