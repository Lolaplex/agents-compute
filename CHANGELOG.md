# Changelog

## 0.1.0 — unreleased

- Initial scaffold: hardware probing with tier/pack recommendations.
- Pluggable engine adapters (Eureka, Ollama, LM Studio, MLX/Cactus,
  local audio) with live capability inventory.
- Capability router with privacy-policy enforcement (`local_only`
  strictly refuses Tier 2 cloud via `PolicyBlockedError`) and loud
  `MissingCapabilityError` install hints.
- VRAM lease coordinator with LRU idle eviction and honest
  `VramExhaustedError` refusal.
- Model download manager (`#202`): curated catalog, streaming progress,
  SHA-256 verification (fail-closed), cancellation, `check_runnable`.
- CLI (`agents-compute probe|resolve|vram|downloads|status|serve`) with
  `--help-json` contract.
- FastMCP server with `compute_*` tools.
