# AGENTS.md — agents-compute Developer Guidelines

## Architecture Principles

- **Compute broker for coding agents**: honest inventory of what a host
  can compute locally — hardware probe, engine discovery, capability
  routing, VRAM coordination, model downloads — as MCP server and CLI.
- **Loud failure, never silent fallback**: a capability with no local
  engine raises `MissingCapabilityError` naming exact install/connect
  guidance. A privacy policy of `local_only` refuses Tier 2 cloud
  routing with `PolicyBlockedError` even when cloud keys exist. Silent
  degradation is a bug.
- **Zero heavy dependencies**: pure Python standard library core
  + `agents-workspace>=0.3.0,<1`. All engine probing uses stdlib
  `urllib.request`. `mcp` is an optional extra — the core installs and
  tests clean on a bare Ubuntu Python 3.12 CI runner.
- **Deterministic tests**: every network/hardware/filesystem touchpoint
  has an injectable callable (`http_get_fn`, `nvidia_smi_fn`,
  `ram_bytes_fn`, `fetch_fn`, `verify_runnable_fn`, `unload_fn`).
  CI never opens a socket or touches a real GPU.
- **Honest downloads**: SHA-256 verification fails closed — a checksum
  mismatch deletes the corrupt artifact and raises. Cancellation is
  cooperative and leaves no partial install masquerading as complete.
- **VRAM is a shared budget**: leases are explicit, LRU idle eviction
  runs before heavy admission, and refusal (`VramExhaustedError`) is
  honest rather than an OOM crash downstream.

## Commands

- Tests: `python -m pytest -q`
- Contract: `python -m agents_compute --help-json`
- Probe: `python -m agents_compute probe`
- Resolve: `python -m agents_compute resolve <capability> [--privacy hybrid]`
- VRAM: `python -m agents_compute vram`
- Downloads: `python -m agents_compute downloads`
- Status: `python -m agents_compute status`
- FastMCP: `python -m agents_compute serve`

## MCP Tools

- `compute_probe`, `compute_resolve`, `compute_vram_status`,
  `compute_downloads_list`, `compute_download_verify`.

## Git

Base branch: `dev`. PRs target `dev`; never push directly to `dev` or `main`.
