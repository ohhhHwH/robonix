# SPDX-License-Identifier: MulanPSL-2.0
"""Resolve the selected robot before opening any sensor connections."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import yaml
from robonix_api import Kind, LifecycleState, Transport

from .writers import CALIBRATION, DEPTH_PNG_LEVEL, SUPPORTED

_SOMA = "robonix/system/soma/get_yaml"
_PREFIX = "robonix/primitive/"
_TIMEOUT = 5.0
_AUXILIARY = {"health/stream", "clock/watch_status"}


@dataclass(frozen=True)
class Binding:
    """A stream keeps its ID across restarts of the same deployment instance."""

    stream_id: str
    provider_id: str
    contract_id: str
    registration_id: str
    transport: str
    required: bool = False
    options: dict = field(default_factory=dict)
    version: str = "1"
    message_type: str = ""
    qos: str = ""
    time_descriptor: dict = field(default_factory=dict)
    component_id: str = ""


def _names(config, key):
    names = config.get(key, [])
    if not isinstance(names, list) or any(
        not isinstance(name, str) or not name or name.strip() != name for name in names
    ):
        raise ValueError(f"{key} must be a list of nonempty names")
    return set(names)


def _exports(component):
    for export in component.get("exports", ()):
        yield export["provider_id"], component["id"]
    for child in component.get("components", ()):
        yield from _exports(child)


def resolve_body(atlas, manifest: Path, config: dict) -> dict:
    """Use deployment names for ownership and Soma for identity and component labels."""
    # A misspelled provider or stream restriction must not enable full recording.
    unknown = config.keys() - {
        "robot_id", "soma", "soma_provider", "providers", "include", "exclude", "required",
        "audio", "auxiliary", "options",
    }
    if unknown:
        raise ValueError(f"Unknown recording settings: {sorted(unknown)}")
    if "include" in config and not _names(config, "include"):
        raise ValueError("include cannot be empty; omit it to select all eligible streams")
    deployment = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    names = set()
    for entry in deployment["primitive"]:
        if entry.get("status") == "disabled":
            continue
        name = entry["name"]
        if not isinstance(name, str) or not name or name.strip() != name or name in names:
            raise ValueError("Deployment primitive names must be unique, trimmed and nonempty")
        names.add(name)
    selected = _names(config, "providers")
    if selected - names:
        raise ValueError(f"Providers absent or disabled in deployment: {sorted(selected - names)}")
    if "providers" in config and not selected:
        raise ValueError("providers cannot be empty")
    requested = config.get("robot_id", "")
    body = {"robot_id": requested, "providers": sorted(selected or names)}
    if not isinstance(requested, str) or requested != requested.strip():
        raise ValueError("robot_id must be a trimmed string")
    if config.get("soma") is False:
        if not requested or not selected:
            raise ValueError("soma: false requires robot_id and explicit providers")
        return body

    candidates = atlas.query(contract_id=_SOMA, transport="grpc", timeout=_TIMEOUT, raise_on_error=True)
    soma_id = config.get("soma_provider")
    if len(candidates) > 1 and not (soma_id and selected and requested):
        raise ValueError("Multiple Soma instances require soma_provider, robot_id and providers")
    active = [
        p.id for p in candidates
        if p.state == LifecycleState.ACTIVE and (not soma_id or soma_id == p.id)
    ]
    if len(active) != 1:
        raise ValueError("Cannot resolve a unique active Soma get_yaml provider")
    with atlas.connect_channel(
        consumer_id=f"record/{uuid4().hex}", provider_id=active[0], contract_id=_SOMA, transport="grpc"
    ) as channel:
        response = channel.call({"robot_id": requested}, timeout=_TIMEOUT)
    robot = yaml.safe_load(response.yaml_text)["robot"]
    if not response.robot_id or response.robot_id != robot["id"] or requested not in ("", response.robot_id):
        raise ValueError("Soma robot_id does not match the selected robot")
    body["robot_id"] = response.robot_id
    body["soma_provider"] = active[0]
    body["components"] = {p: label for p, label in _exports(robot) if p in body["providers"]}
    return body


def _selectors(provider, suffix):
    return _PREFIX + suffix, suffix, f"{provider}:{_PREFIX}{suffix}", f"{provider}:{suffix}"


def _validate_rates(settings, providers):
    if not isinstance(settings, dict):
        raise ValueError("options must be a mapping")
    for selector, options in settings.items():
        if not isinstance(selector, str) or not isinstance(options, dict):
            raise ValueError("Each stream selector must name a mapping of options")
        if "max_hz" not in options:
            continue
        pid, qualified, suffix = selector.rpartition(":")
        contract = _PREFIX + suffix.removeprefix(_PREFIX)
        if contract not in SUPPORTED or (qualified and pid not in providers):
            raise ValueError(f"Unknown stream selector for max_hz: {selector}")
        if contract == _PREFIX + "audio/mic" or contract in CALIBRATION:
            raise ValueError(f"{selector} must be recorded continuously. Remove max_hz")
        hz = options["max_hz"]
        if type(hz) not in (int, float) or not 0 < hz <= 1_000_000_000:
            raise ValueError(f"{selector} max_hz must be a positive number up to 1 GHz")


def _stream_options(settings, pid, suffix):
    options = {}
    for key in _selectors(pid, suffix):
        options.update(settings.get(key, {}))
    unknown = options.keys() - {
        "audio_encoding", "sample_rate", "channels", "depth_unit", "png_compress_level", "rgb_format",
        "domain_id", "schema_version", "max_hz",
    }
    if unknown:
        raise ValueError(f"Unknown options for {pid}:{suffix}: {sorted(unknown)}")
    if options.get("depth_unit", "mm") not in ("mm", "raw"):
        raise ValueError("depth_unit must be mm or raw")
    if suffix == "camera/depth" and options.setdefault("depth_unit", "mm") == "mm":
        options.setdefault("png_compress_level", DEPTH_PNG_LEVEL)
    if suffix == "camera/rgb" and options.setdefault("rgb_format", "mp4") not in ("mp4", "png"):
        raise ValueError("rgb_format must be mp4 or png")
    level = options.get("png_compress_level", 1)
    if type(level) is not int or not 0 <= level <= 9:
        raise ValueError("png_compress_level must be an integer from 0 to 9")
    for key in ("sample_rate", "channels", "schema_version"):
        if key in options and (type(options[key]) is not int or options[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    return options


def _reason(contract, suffix, config, included, excluded, required):
    if contract is None or contract.id not in SUPPORTED:
        return "No writer for this contract"
    mode = "rpc_server_stream" if suffix in _AUXILIARY else "topic_out"
    dtype = contract.io_srv_type if mode == "rpc_server_stream" else contract.io_msg_type
    if contract.mode != mode or contract.version != "1" or dtype != SUPPORTED[contract.id][0]:
        return "Unsupported mode, version or message type"
    if excluded:
        return "Excluded by configuration"
    if suffix == "audio/mic" and not (config.get("audio") is True and (included or required)):
        return "Microphone requires audio: true and explicit selection"
    if suffix in _AUXILIARY and config.get("auxiliary") is not True:
        return "Auxiliary stream disabled"
    if config.get("include") and not (included or required):
        return "Outside the selected streams"
    return ""


def discover_streams(atlas, body: dict, config: dict) -> tuple[list[Binding], list[dict]]:
    """Propagate query failures so an unavailable catalog cannot retire live streams."""
    included, excluded, required = (_names(config, key) for key in ("include", "exclude", "required"))
    settings = config.get("options", {})
    _validate_rates(settings, body["providers"])
    contracts = {c.id: c for c in atlas.list_contracts("", timeout=_TIMEOUT, raise_on_error=True)}
    providers = atlas.query(kind=Kind.PRIMITIVE, timeout=_TIMEOUT, raise_on_error=True)
    selected = set(body["providers"])
    active = {p.id: p for p in providers if p.id in selected and p.state == LifecycleState.ACTIVE}
    skipped = [{"provider_id": pid, "reason": "Provider not active"} for pid in sorted(selected - active.keys())]
    bindings = []
    matched = set()
    for pid, provider in sorted(active.items()):
        outputs = defaultdict(dict)
        for cap in provider.capabilities:
            contract = contracts.get(cap.contract_id)
            if contract is None or contract.mode in ("topic_out", "rpc_server_stream"):
                outputs[cap.contract_id][cap.transport] = cap
        # Include calibration on the same provider as the selected image.
        selection = included.copy()
        for image in ("camera/rgb", "camera/depth"):
            keys = set(_selectors(pid, image))
            if _PREFIX + image in outputs and keys & (included | required) and not keys & excluded:
                selection.update(CALIBRATION)
        for cid, alternatives in sorted(outputs.items()):
            suffix = cid.removeprefix(_PREFIX)
            selectors = set(_selectors(pid, suffix))
            contract = contracts.get(cid)
            reason = _reason(
                contract, suffix, config, selectors & selection, selectors & excluded, selectors & required,
            )
            cap = alternatives.get(Transport.GRPC)
            if suffix not in _AUXILIARY:
                cap = alternatives.get(Transport.ROS2, cap)
            options = _stream_options(settings, pid, suffix)
            if cap is None:
                reason = reason or "No supported transport"
            if suffix == "clock/watch_status" and not options.get("domain_id"):
                reason = reason or "Missing clock domain_id"
            if reason:
                skipped.append({"provider_id": pid, "contract_id": cid, "reason": reason})
                continue
            matched.update(selectors)
            bindings.append(Binding(
                stream_id=f"{quote(pid, safe='')}__{suffix.replace('/', '_')}",
                provider_id=pid, contract_id=cid, registration_id=provider.registration_id,
                transport=cap.transport.name.lower(), required=bool(selectors & required),
                options=options, version=contract.version,
                message_type=contract.io_msg_type or contract.io_srv_type,
                qos=getattr(cap.params, "qos_profile", ""),
                time_descriptor=asdict(cap.time_descriptor) if cap.time_descriptor else {},
                component_id=body.get("components", {}).get(pid, ""),
            ))
    for key in sorted((required | included) - matched):
        skipped.append({"selector": key, "required": key in required, "reason": "No matching recordable stream"})
    return bindings, skipped
