"""FastMCP server for agents-compute — compute brokering tools."""
from __future__ import annotations

import json

try:
    from agents_workspace.mcpserve import MCPServer as FastMCP
except ImportError:  # pragma: no cover - legacy fallback
    from mcp.server.fastmcp import FastMCP

from . import __version__
from .downloads import DownloadManager, default_cache_dir
from .engines import probe_engines
from .hardware import probe_hardware
from .router import ComputeRouter, MissingCapabilityError, PolicyBlockedError
from .vram import VramCoordinator

mcp = FastMCP("agents-compute")


def _error(exc: Exception) -> str:
    payload = {"ok": False, "error": str(exc)}
    if hasattr(exc, "to_dict"):
        payload.update(exc.to_dict())
    return json.dumps(payload, sort_keys=True)


@mcp.tool()
def compute_probe() -> str:
    """Probe hardware + local engine inventory."""
    profile = probe_hardware()
    engines = probe_engines()
    return json.dumps({
        "ok": True,
        "version": __version__,
        "hardware": profile.to_dict(),
        "engines": [e.to_dict() for e in engines],
    }, sort_keys=True)


@mcp.tool()
def compute_resolve(capability: str, privacy: str = "hybrid") -> str:
    """Resolve a capability to a concrete engine under a privacy policy."""
    engines = probe_engines()
    router = ComputeRouter(engines=list(engines))
    try:
        decision = router.resolve(capability, privacy=privacy)
        return json.dumps({"ok": True, "decision": decision.to_dict()}, sort_keys=True)
    except (MissingCapabilityError, PolicyBlockedError) as exc:
        return _error(exc)
    except Exception as exc:  # noqa: BLE001 - tools report errors as data
        return _error(exc)


@mcp.tool()
def compute_vram_status(budget_mb: int = 8192) -> str:
    """Report the VRAM lease table against a budget."""
    coordinator = VramCoordinator(budget_mb)
    return json.dumps({"ok": True, **coordinator.status()}, sort_keys=True)


@mcp.tool()
def compute_downloads_list() -> str:
    """List the curated download catalog with install state."""
    manager = DownloadManager(default_cache_dir())
    return json.dumps({"ok": True, "downloads": manager.list()}, sort_keys=True)


@mcp.tool()
def compute_download_verify(download_id: str) -> str:
    """Post-install runnable verification for one catalog artifact."""
    manager = DownloadManager(default_cache_dir())
    try:
        result = manager.check_runnable(download_id)
        return json.dumps({"ok": result.get("runnable", False), **result}, sort_keys=True)
    except Exception as exc:  # noqa: BLE001
        return _error(exc)


def serve() -> int:
    mcp.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(serve())
