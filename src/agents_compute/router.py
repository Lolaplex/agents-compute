"""Capability routing with privacy-policy enforcement.

Loud, honest routing: a missing local capability raises with install
guidance; ``local_only`` privacy strictly refuses Tier 2 cloud providers.
Never silent fallback.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .engines import ENGINE_SPECS, EngineStatus, install_hint_for

PrivacyPolicy = Literal["local_only", "hybrid", "cloud_allowed"]
Tier = Literal[0, 1, 2]  # 0 = Local Tiny, 1 = Local Private Mid, 2 = Cloud Frontier

POLICIES: tuple[str, ...] = ("local_only", "hybrid", "cloud_allowed")

TIER_HINTS = {
    "llm.tiny": 0,
    "audio.stt": 0,
    "audio.tts": 0,
}

CLOUD_TIER = 2


class MissingCapabilityError(RuntimeError):
    """No local engine can serve the requested capability."""

    def __init__(self, capability: str, install_hint: str, candidate_engines: list[str]):
        self.capability = capability
        self.install_hint = install_hint
        self.candidate_engines = list(candidate_engines)
        super().__init__(
            f"capability {capability!r} unavailable locally. "
            f"{install_hint} (candidates: {', '.join(candidate_engines) or 'none'})"
        )

    def to_dict(self) -> dict:
        return {
            "error": "missing_capability",
            "capability": self.capability,
            "install_hint": self.install_hint,
            "candidate_engines": list(self.candidate_engines),
        }


class PolicyBlockedError(RuntimeError):
    """Privacy policy blocks the only available route for a capability."""

    def __init__(self, capability: str, privacy_policy: str, reason: str):
        self.capability = capability
        self.privacy_policy = privacy_policy
        self.reason = reason
        super().__init__(
            f"privacy policy {privacy_policy!r} blocks capability {capability!r}: {reason}"
        )

    def to_dict(self) -> dict:
        return {
            "error": "policy_blocked",
            "capability": self.capability,
            "privacy_policy": self.privacy_policy,
            "reason": self.reason,
        }


@dataclass
class RouteDecision:
    capability: str
    tier: int
    engine_id: str
    base_url: str
    privacy_policy: str
    reason: str

    def to_dict(self) -> dict:
        return {
            "capability": self.capability,
            "tier": self.tier,
            "engine_id": self.engine_id,
            "base_url": self.base_url,
            "privacy_policy": self.privacy_policy,
            "reason": self.reason,
        }


@dataclass
class ComputeRouter:
    """Resolve capabilities against a live engine inventory."""

    engines: list[EngineStatus] = field(default_factory=list)
    tier_map: dict = field(default_factory=lambda: dict(TIER_HINTS))

    def tier_for(self, capability: str, engine: EngineStatus) -> int:
        if capability in self.tier_map:
            return int(self.tier_map[capability])
        if engine.kind == "cactus":
            return 0
        return 1

    def _local_match(self, capability: str) -> EngineStatus | None:
        for status in self.engines:
            if status.reachable and capability in status.capabilities:
                return status
        return None

    def resolve(
        self,
        capability: str,
        *,
        privacy: PrivacyPolicy = "hybrid",
        preferred_tier: int | None = None,
        cloud_providers: dict[str, list[str]] | None = None,
    ) -> RouteDecision:
        """Route a capability to a concrete endpoint.

        ``cloud_providers`` maps provider id -> capabilities served.
        """
        if privacy not in POLICIES:
            raise ValueError(f"unknown privacy policy {privacy!r}; expected one of {POLICIES}")

        match = self._local_match(capability)
        if match is not None:
            tier = self.tier_for(capability, match)
            return RouteDecision(
                capability=capability,
                tier=tier,
                engine_id=match.id,
                base_url=match.base_url,
                privacy_policy=privacy,
                reason=f"local engine {match.id!r} reachable",
            )

        cloud_match = None
        for provider, caps in (cloud_providers or {}).items():
            if capability in caps:
                cloud_match = provider
                break

        if privacy == "local_only":
            if cloud_match:
                raise PolicyBlockedError(
                    capability, privacy,
                    f"no local engine serves {capability!r} and Tier 2 cloud provider "
                    f"{cloud_match!r} is forbidden under local_only",
                )
            hint, candidates = install_hint_for(capability, self.engines)
            raise MissingCapabilityError(capability, hint, candidates)

        if cloud_match and privacy in {"hybrid", "cloud_allowed"}:
            if preferred_tier is not None and preferred_tier < CLOUD_TIER:
                raise PolicyBlockedError(
                    capability, privacy,
                    f"preferred_tier={preferred_tier} excludes Tier 2 cloud routing",
                )
            return RouteDecision(
                capability=capability,
                tier=CLOUD_TIER,
                engine_id=cloud_match,
                base_url="",
                privacy_policy=privacy,
                reason=f"no local engine; routed to Tier 2 cloud provider {cloud_match!r}",
            )

        hint, candidates = install_hint_for(capability, self.engines)
        raise MissingCapabilityError(capability, hint, candidates)


def router_from_inventory(statuses: list[EngineStatus]) -> ComputeRouter:
    return ComputeRouter(engines=list(statuses))


def known_capabilities() -> list[str]:
    caps: list[str] = []
    for spec in ENGINE_SPECS:
        for cap in spec.capabilities:
            if cap not in caps:
                caps.append(cap)
    return sorted(caps)
