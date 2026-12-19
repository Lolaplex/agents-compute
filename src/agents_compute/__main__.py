"""CLI entry point for agents-compute."""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .downloads import (
    ChecksumMismatchError,
    DownloadCancelledError,
    DownloadManager,
    UnknownDownloadError,
    catalog_json,
    default_cache_dir,
)
from .engines import probe_engines
from .hardware import probe_hardware
from .router import ComputeRouter, MissingCapabilityError, POLICIES, PolicyBlockedError
from .vram import VramCoordinator

READ_ONLY = "read-only"
MUTATING = "mutating"

_CONTRACT_NOTE = {
    "field": "side_effects",
    "rule": (
        "Read commands[name].side_effects. "
        "Missing side_effects metadata means mutating. "
        "probe/resolve/vram/downloads/status are read-only inventory verbs; "
        "downloads --download writes model artifacts into the cache dir."
    ),
}


def _cmd(summary: str, *, side_effects: str, args: list | None = None) -> dict:
    return {"summary": summary, "side_effects": side_effects, "args": args or []}


def help_json() -> dict:
    return {
        "name": "agents-compute",
        "version": __version__,
        "description": "Pluggable local compute broker: hardware probe, engine discovery, capability routing, VRAM coordination, model downloads.",
        "contract": _CONTRACT_NOTE,
        "commands": {
            "probe": _cmd("hardware profile + live local engine capability inventory", side_effects=READ_ONLY),
            "resolve": _cmd("route a capability to a concrete engine under a privacy policy", side_effects=READ_ONLY,
                            args=[{"name": "capability", "help": "e.g. vision.detect, media.gen.image, llm.chat"},
                                  {"name": "--privacy", "help": "local_only | hybrid | cloud_allowed"}]),
            "vram": _cmd("VRAM lease table against the configured budget", side_effects=READ_ONLY),
            "downloads": _cmd("curated model catalog, install state, download/verify/remove actions", side_effects=READ_ONLY,
                              args=[{"name": "--download", "help": "download one catalog artifact (writes cache dir)"},
                                    {"name": "--verify", "help": "post-install runnable check"},
                                    {"name": "--catalog", "help": "raw catalog JSON"}]),
            "status": _cmd("one-shot readiness rollup", side_effects=READ_ONLY),
            "serve": _cmd("run the FastMCP server", side_effects=READ_ONLY),
        },
        "flags": ["--help-json"],
    }


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def _inventory() -> tuple:
    return probe_hardware(), probe_engines()


def _cmd_probe(_args) -> int:
    profile, engines = _inventory()
    _print_json({
        "ok": True,
        "version": __version__,
        "hardware": profile.to_dict(),
        "engines": [e.to_dict() for e in engines],
    })
    return 0


def _cmd_resolve(args) -> int:
    _, engines = _inventory()
    router = ComputeRouter(engines=list(engines))
    try:
        decision = router.resolve(
            args.capability,
            privacy=args.privacy,
            preferred_tier=args.preferred_tier,
            cloud_providers=_cloud_providers(args),
        )
    except (MissingCapabilityError, PolicyBlockedError) as exc:
        _print_json({"ok": False, **exc.to_dict()})
        return 1
    except ValueError as exc:
        _print_json({"ok": False, "error": str(exc)})
        return 2
    _print_json({"ok": True, "decision": decision.to_dict()})
    return 0


def _cloud_providers(args) -> dict | None:
    if not args.cloud:
        return None
    providers: dict[str, list[str]] = {}
    for entry in args.cloud:
        provider, _, caps = entry.partition(":")
        providers[provider] = [c.strip() for c in caps.split(",") if c.strip()]
    return providers


def _cmd_vram(args) -> int:
    coordinator = VramCoordinator(args.budget)
    _print_json({"ok": True, **coordinator.status()})
    return 0


def _cmd_downloads(args) -> int:
    if args.catalog:
        _print_json({"ok": True, "catalog": catalog_json()})
        return 0
    manager = DownloadManager(default_cache_dir())
    if args.download:
        try:
            rec = manager.download(args.download)
        except UnknownDownloadError as exc:
            _print_json({"ok": False, "error": str(exc)})
            return 2
        except (ChecksumMismatchError, DownloadCancelledError) as exc:
            _print_json({"ok": False, "error": str(exc)})
            return 1
        except Exception as exc:  # noqa: BLE001 - CLI reports loud errors as data
            _print_json({"ok": False, "error": str(exc)})
            return 1
        _print_json({"ok": True, "download": rec.to_dict()})
        return 0
    if args.verify:
        try:
            result = manager.check_runnable(args.verify)
        except UnknownDownloadError as exc:
            _print_json({"ok": False, "error": str(exc)})
            return 2
        _print_json({"ok": result.get("runnable", False), **result})
        return 0 if result.get("runnable") else 1
    _print_json({"ok": True, "cache_dir": str(manager.cache_dir), "downloads": manager.list()})
    return 0


def _cmd_status(_args) -> int:
    profile, engines = _inventory()
    reachable = [e.id for e in engines if e.reachable]
    capabilities = sorted({cap for e in engines if e.reachable for cap in e.capabilities})
    _print_json({
        "ok": True,
        "version": __version__,
        "hardware": profile.to_dict(),
        "engines_reachable": reachable,
        "engines_total": len(engines),
        "capabilities_local": capabilities,
        "cache_dir": str(default_cache_dir()),
    })
    return 0


def _cmd_serve(_args) -> int:
    from .mcp_server import serve
    return int(serve() or 0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agents-compute",
        description="Pluggable local compute broker for AI coding agents.",
    )
    parser.add_argument("--help-json", action="store_true",
                        help="Emit the machine-readable CLI contract as JSON.")
    parser.add_argument("--version", action="version", version=f"agents-compute {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("probe", help="hardware + engine inventory")

    rs = sub.add_parser("resolve", help="route a capability")
    rs.add_argument("capability")
    rs.add_argument("--privacy", default="hybrid", choices=list(POLICIES))
    rs.add_argument("--preferred-tier", type=int, default=None)
    rs.add_argument("--cloud", action="append", default=[],
                    help="cloud provider declaration, e.g. openrouter:llm.chat,vision.vlm")

    vr = sub.add_parser("vram", help="VRAM lease table")
    vr.add_argument("--budget", type=int, default=8192, help="VRAM budget in MB")

    dl = sub.add_parser("downloads", help="model download manager")
    dl.add_argument("--catalog", action="store_true")
    dl.add_argument("--download", default="", metavar="ID")
    dl.add_argument("--verify", default="", metavar="ID")

    sub.add_parser("status", help="readiness rollup")
    sub.add_parser("serve", help="run the FastMCP server")
    return parser


_COMMANDS = {
    "probe": _cmd_probe,
    "resolve": _cmd_resolve,
    "vram": _cmd_vram,
    "downloads": _cmd_downloads,
    "status": _cmd_status,
    "serve": _cmd_serve,
}


def main(argv: list | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "help_json", False):
        _print_json(help_json())
        return 0
    handler = _COMMANDS.get(args.command or "")
    if handler is None:
        parser.print_help()
        return 2
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
