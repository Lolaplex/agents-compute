"""VRAM lease coordination — models share one honest memory budget.

Leases are explicit; admitting a heavy model evicts least-recently-used
idle leases (via injectable ``unload_fn``) before refusing. Refusal is a
loud ``VramExhaustedError``, never a downstream OOM crash.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass


@dataclass
class VramLease:
    lease_id: str
    engine_id: str
    model_id: str
    vram_mb: int
    acquired_at: float
    last_used_at: float

    def to_dict(self) -> dict:
        return {
            "lease_id": self.lease_id,
            "engine_id": self.engine_id,
            "model_id": self.model_id,
            "vram_mb": self.vram_mb,
            "acquired_at": self.acquired_at,
            "last_used_at": self.last_used_at,
        }


class VramExhaustedError(RuntimeError):
    """Active non-evictable leases exceed the VRAM budget."""

    def __init__(self, budget_mb: int, active_mb: int, requested_mb: int):
        self.budget_mb = budget_mb
        self.active_mb = active_mb
        self.requested_mb = requested_mb
        super().__init__(
            f"VRAM exhausted: active leases {active_mb} MB + requested {requested_mb} MB "
            f"exceed budget {budget_mb} MB and no idle lease is evictable"
        )

    def to_dict(self) -> dict:
        return {
            "error": "vram_exhausted",
            "budget_mb": self.budget_mb,
            "active_mb": self.active_mb,
            "requested_mb": self.requested_mb,
        }


def _default_unload(engine_id: str, model_id: str) -> bool:  # pragma: no cover - placeholder only
    raise RuntimeError(
        f"no unload_fn wired: cannot evict {model_id!r} from {engine_id!r}"
    )


class VramCoordinator:
    """Track leases against a VRAM budget with LRU idle eviction."""

    def __init__(self, budget_mb: int, *, unload_fn=None):
        if budget_mb <= 0:
            raise ValueError("budget_mb must be positive")
        self.budget_mb = int(budget_mb)
        self.unload_fn = unload_fn or _default_unload
        self._leases: dict[str, VramLease] = {}

    @property
    def leases(self) -> list[VramLease]:
        return sorted(self._leases.values(), key=lambda l: l.acquired_at)

    @property
    def active_mb(self) -> int:
        return sum(l.vram_mb for l in self._leases.values())

    @property
    def free_mb(self) -> int:
        return self.budget_mb - self.active_mb

    def acquire(
        self,
        engine_id: str,
        model_id: str,
        vram_mb: int,
        *,
        evictable_ids: set[str] | None = None,
        now: float | None = None,
    ) -> VramLease:
        """Admit a model lease, evicting LRU idle leases when needed.

        ``evictable_ids`` lists lease ids eligible for eviction; when
        omitted, every OTHER lease is considered evictable.
        """
        now = time.time() if now is None else now
        vram_mb = int(vram_mb)
        if vram_mb <= 0:
            raise ValueError("vram_mb must be positive")

        if vram_mb > self.budget_mb:
            raise VramExhaustedError(self.budget_mb, self.active_mb, vram_mb)

        needed = vram_mb - self.free_mb
        if needed > 0:
            candidates = [
                l for l in sorted(self._leases.values(), key=lambda l: l.last_used_at)
                if evictable_ids is None or l.lease_id in evictable_ids
            ]
            evicted = []
            for lease in candidates:
                if needed <= 0:
                    break
                ok = bool(self.unload_fn(lease.engine_id, lease.model_id))
                if ok:
                    needed -= lease.vram_mb
                    evicted.append(lease.lease_id)
            for lease_id in evicted:
                del self._leases[lease_id]
            if needed > 0:
                raise VramExhaustedError(self.budget_mb, self.active_mb, vram_mb)

        lease = VramLease(
            lease_id=uuid.uuid4().hex[:16],
            engine_id=engine_id,
            model_id=model_id,
            vram_mb=vram_mb,
            acquired_at=now,
            last_used_at=now,
        )
        self._leases[lease.lease_id] = lease
        return lease

    def release(self, lease_id: str) -> bool:
        return self._leases.pop(lease_id, None) is not None

    def touch(self, lease_id: str, *, now: float | None = None) -> bool:
        lease = self._leases.get(lease_id)
        if lease is None:
            return False
        lease.last_used_at = time.time() if now is None else now
        return True

    def status(self) -> dict:
        return {
            "budget_mb": self.budget_mb,
            "active_mb": self.active_mb,
            "free_mb": self.free_mb,
            "leases": [l.to_dict() for l in self.leases],
        }
