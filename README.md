# agents-compute

Pluggable local compute broker for AI coding agents — sibling to
agents-voice, agents-ears, and agents-eyes in the Lolaplex suite.

It answers one question honestly: **what compute can this host actually
provide right now, and what does a requested capability cost?**

- **Hardware probing** — CPU cores, real RAM, GPU VRAM (nvidia-smi) or
  Apple Silicon unified memory, tier/pack recommendations.
- **Engine discovery** — Eureka (`:9932`), Ollama (`:11434`),
  LM Studio (`:1234`), MLX/Cactus (`:8080`), local audio feelers.
  Pluggable adapters over stdlib `urllib.request`.
- **Capability routing** — resolves a requested capability
  (`llm.chat`, `vision.detect`, `media.gen.image`, …) to a concrete local
  engine or tier-2 cloud provider, governed by a privacy policy
  (`local_only` / `hybrid` / `cloud_allowed`). Loud
  `MissingCapabilityError` with install hints — never silent fallback.
  `local_only` strictly refuses cloud routing with `PolicyBlockedError`.
- **VRAM coordination** — lease tracking with LRU idle eviction so
  Whisper + Vision + LLM never OOM-crash each other.
- **Download manager** (`#202`) — curated local model catalog (Cactus
  runtime, faster-whisper, sherpa-onnx KWS/ASR, local TTS, Vosk
  wake-word) with streaming progress, SHA-256 verification (fails closed
  on mismatch), cancellation, and post-install `check_runnable`.

## Install

```bash
pip install -e .          # core, zero heavy deps
pip install -e .[mcp]     # FastMCP transport
pip install -e .[test]    # pytest
```

`agents-workspace` is the only required dependency (install it from the
Lolaplex suite first: `pip install git+https://github.com/Lolaplex/agents-workspace.git@dev`).

## CLI

```bash
agents-compute --help-json   # machine-readable contract
agents-compute probe         # hardware + engine inventory
agents-compute resolve vision.detect --privacy hybrid
agents-compute vram          # lease table vs budget
agents-compute downloads     # catalog + install state
agents-compute status        # one-shot readiness rollup
agents-compute serve         # FastMCP server
```

## MCP tools

`compute_probe`, `compute_resolve`, `compute_vram_status`,
`compute_downloads_list`, `compute_download_verify`.
