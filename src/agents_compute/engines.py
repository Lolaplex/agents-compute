"""Pluggable local engine adapters and live capability inventory.

Adapters probe local HTTP endpoints over stdlib ``urllib.request``.
Everything is injectable (``http_get_fn``) so tests never open a socket.
"""
from __future__ import annotations

import json
import socket
import urllib.request
from dataclasses import dataclass, field


@dataclass
class EngineSpec:
    id: str
    kind: str
    base_url: str
    capabilities: list[str]
    probe_path: str = ""
    install_hint: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "base_url": self.base_url,
            "capabilities": list(self.capabilities),
        }


@dataclass
class EngineStatus:
    id: str
    kind: str
    base_url: str
    reachable: bool
    capabilities: list[str]
    models: list[str] = field(default_factory=list)
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "base_url": self.base_url,
            "reachable": self.reachable,
            "capabilities": list(self.capabilities),
            "models": list(self.models),
            "detail": self.detail,
        }


def default_http_get(url: str, timeout: float = 1.5) -> dict | list | str | None:
    """GET a JSON payload over stdlib urllib. Returns None on any failure."""
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - loopback-only URLs
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - probe is best-effort, failure = unreachable
        return None
    try:
        return json.loads(body)
    except ValueError:
        return body


ENGINE_SPECS: list[EngineSpec] = [
    EngineSpec(
        id="eureka",
        kind="eureka",
        base_url="http://127.0.0.1:9932",
        capabilities=[
            "llm.chat", "vision.detect", "vision.depth",
            "media.gen.image", "media.gen.video", "media.gen.3d", "media.gen.audio",
        ],
        probe_path="/v1/status",
        install_hint="Install Eureka Engine and start it on http://127.0.0.1:9932",
    ),
    EngineSpec(
        id="ollama",
        kind="ollama",
        base_url="http://127.0.0.1:11434",
        capabilities=["llm.chat", "llm.embed", "vision.vlm"],
        probe_path="/api/tags",
        install_hint="Install Ollama from https://ollama.com and run `ollama serve`",
    ),
    EngineSpec(
        id="lmstudio",
        kind="lmstudio",
        base_url="http://127.0.0.1:1234",
        capabilities=["llm.chat", "llm.embed"],
        probe_path="/v1/models",
        install_hint="Install LM Studio and enable its local server on port 1234",
    ),
    EngineSpec(
        id="cactus",
        kind="cactus",
        base_url="http://127.0.0.1:8080",
        capabilities=["llm.chat", "llm.tiny"],
        probe_path="/v1/models",
        install_hint="Install the Cactus/MLX runtime and start it on port 8080",
    ),
    EngineSpec(
        id="local-audio",
        kind="audio",
        base_url="",
        capabilities=["audio.stt", "audio.tts"],
        probe_path="",
        install_hint="Install agents-ears and agents-voice for local audio.stt/audio.tts",
    ),
]


def _extract_models(spec: EngineSpec, payload) -> list[str]:
    """Best-effort model name extraction from engine probe payloads."""
    if not isinstance(payload, (dict, list)):
        return []
    items = payload.get("data") if isinstance(payload, dict) else payload
    if items is None and isinstance(payload, dict):
        items = payload.get("models")
    if not isinstance(items, list):
        return []
    names = []
    for item in items:
        if isinstance(item, str):
            names.append(item)
        elif isinstance(item, dict):
            name = item.get("id") or item.get("name") or item.get("model")
            if isinstance(name, str):
                names.append(name)
    return names


def _importable(module: str) -> bool:
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def _probe_local_audio() -> EngineStatus | None:
    """agents-ears / agents-voice presence probe (importable siblings)."""
    stt = _importable("agents_ears")
    tts = _importable("agents_voice")
    caps = []
    if stt:
        caps.append("audio.stt")
    if tts:
        caps.append("audio.tts")
    spec = next(s for s in ENGINE_SPECS if s.id == "local-audio")
    if not caps:
        return EngineStatus(
            id=spec.id, kind=spec.kind, base_url="",
            reachable=False, capabilities=list(spec.capabilities),
            detail="agents-ears/agents-voice not installed",
        )
    return EngineStatus(
        id=spec.id, kind=spec.kind, base_url="",
        reachable=True, capabilities=caps,
        detail="local python packages",
    )


def probe_engine(spec: EngineSpec, *, http_get_fn=None) -> EngineStatus:
    if spec.id == "local-audio":
        status = _probe_local_audio()
        assert status is not None
        return status
    http_get_fn = http_get_fn or default_http_get
    url = f"{spec.base_url}{spec.probe_path}"
    payload = http_get_fn(url)
    if payload is None:
        return EngineStatus(
            id=spec.id, kind=spec.kind, base_url=spec.base_url,
            reachable=False, capabilities=list(spec.capabilities),
            detail="connection refused",
        )
    return EngineStatus(
        id=spec.id, kind=spec.kind, base_url=spec.base_url,
        reachable=True, capabilities=list(spec.capabilities),
        models=_extract_models(spec, payload),
        detail="ok",
    )


def probe_engines(endpoints: dict[str, str] | None = None, *, http_get_fn=None) -> list[EngineStatus]:
    """Probe all engine adapters; ``endpoints`` may override base URLs."""
    statuses = []
    for spec in ENGINE_SPECS:
        if endpoints and spec.id in endpoints:
            spec = EngineSpec(
                id=spec.id, kind=spec.kind, base_url=endpoints[spec.id],
                capabilities=spec.capabilities, probe_path=spec.probe_path,
                install_hint=spec.install_hint,
            )
        statuses.append(probe_engine(spec, http_get_fn=http_get_fn))
    return statuses


def install_hint_for(capability: str, statuses: list[EngineStatus]) -> tuple[str, list[str]]:
    """Find engines that *could* serve a capability, with install hints."""
    candidates = []
    hints = []
    for spec in ENGINE_SPECS:
        if capability in spec.capabilities:
            candidates.append(spec.id)
            hints.append(spec.install_hint)
    hint = hints[0] if hints else f"No local engine advertises {capability!r}."
    return hint, candidates


def loopback_reachable(base_url: str, timeout: float = 0.5) -> bool:
    """Cheap TCP connect probe (used only when callers want raw reachability)."""
    host, _, port_s = base_url.removeprefix("http://").removeprefix("https://").partition(":")
    try:
        with socket.create_connection((host, int(port_s or 80)), timeout=timeout):
            return True
    except OSError:
        return False
