import pytest

from agents_compute.vram import VramCoordinator, VramExhaustedError


def make(budget=8192, unloads=None):
    calls = []
    if unloads is None:
        def unload(engine_id, model_id):
            calls.append((engine_id, model_id))
            return True
    else:
        def unload(engine_id, model_id):
            calls.append((engine_id, model_id))
            return unloads
    coord = VramCoordinator(budget, unload_fn=unload)
    return coord, calls


class TestAcquire:
    def test_simple_acquire(self):
        coord, _ = make()
        lease = coord.acquire("ollama", "llama3.1:8b", 4096, now=100.0)
        assert lease.vram_mb == 4096
        assert coord.active_mb == 4096
        assert coord.free_mb == 8192 - 4096

    def test_within_budget_no_eviction(self):
        coord, calls = make()
        coord.acquire("a", "m1", 2000, now=1.0)
        coord.acquire("b", "m2", 2000, now=2.0)
        assert calls == []
        assert len(coord.leases) == 2

    def test_lru_idle_evicted_before_heavy_acquire(self):
        coord, calls = make(budget=8192)
        old = coord.acquire("ears", "whisper-small", 2000, now=1.0)
        newer = coord.acquire("eyes", "vision-detect", 2000, now=2.0)
        coord.touch(newer.lease_id, now=50.0)  # whisper is the LRU idle lease
        heavy = coord.acquire("ollama", "llama3.1:8b", 6000, now=60.0)
        assert ("ears", "whisper-small") in calls
        remaining = {l.model_id for l in coord.leases}
        assert "whisper-small" not in remaining
        assert "vision-detect" in remaining
        assert heavy.model_id == "llama3.1:8b"
        assert coord.active_mb == 2000 + 6000

    def test_lru_order_oldest_first(self):
        coord, calls = make(budget=8000)
        coord.acquire("e", "m1", 1000, now=1.0)
        coord.acquire("e", "m2", 1000, now=2.0)
        coord.acquire("e", "m3", 1000, now=3.0)
        # need 7000 for new model: free 5000 -> evict m1 (1000), then m2 (1000)
        coord.acquire("e", "heavy", 7000, now=4.0)
        evicted = [m for _, m in calls]
        assert evicted[:2] == ["m1", "m2"]

    def test_exact_fit_after_eviction(self):
        coord, _ = make(budget=4000)
        coord.acquire("e", "small", 2000, now=1.0)
        lease = coord.acquire("e", "big", 4000, now=2.0)
        assert coord.active_mb == 4000
        assert lease.model_id == "big"


class TestRefusal:
    def test_oom_refusal_when_non_evictable(self):
        coord, _ = make(budget=4096)
        pinned = coord.acquire("ollama", "pinned", 4096, now=1.0)
        # nothing is evictable: active lease consumes whole budget
        with pytest.raises(VramExhaustedError) as err:
            coord.acquire("eyes", "vision", 512, now=2.0, evictable_ids=set())
        assert err.value.budget_mb == 4096
        assert err.value.requested_mb == 512

    def test_oversize_model_refused_immediately(self):
        coord, calls = make(budget=2048)
        with pytest.raises(VramExhaustedError):
            coord.acquire("e", "huge", 4096, now=1.0)
        assert calls == []  # no eviction attempted for impossible fit

    def test_failed_unload_means_refusal(self):
        coord, _ = make(budget=2048, unloads=False)
        coord.acquire("e", "stuck", 2048, now=1.0)
        with pytest.raises(VramExhaustedError):
            coord.acquire("e", "next", 512, now=2.0)

    def test_error_serializes(self):
        try:
            coord, _ = make(budget=1024)
            coord.acquire("e", "huge", 4096)
        except VramExhaustedError as exc:
            assert exc.to_dict()["error"] == "vram_exhausted"


class TestLifecycle:
    def test_release_frees_budget(self):
        coord, _ = make()
        lease = coord.acquire("e", "m", 2000, now=1.0)
        assert coord.release(lease.lease_id)
        assert coord.active_mb == 0
        assert not coord.release(lease.lease_id)  # double release

    def test_touch_updates_last_used(self):
        coord, _ = make()
        lease = coord.acquire("e", "m", 1000, now=1.0)
        assert coord.touch(lease.lease_id, now=99.0)
        assert coord.leases[0].last_used_at == 99.0
        assert not coord.touch("nonexistent")

    def test_evictable_ids_restrict_eviction(self):
        coord, calls = make(budget=2048)
        pinned = coord.acquire("e", "pinned", 1024, now=1.0)
        free = coord.acquire("e", "free", 1024, now=2.0)
        # budget full; only `free` may be evicted
        coord.acquire("e", "next", 1024, now=3.0, evictable_ids={free.lease_id})
        models = {l.model_id for l in coord.leases}
        assert "pinned" in models and "next" in models and "free" not in models

    def test_status_shape(self):
        coord, _ = make()
        coord.acquire("ollama", "m", 1024, now=1.0)
        data = coord.status()
        assert data["budget_mb"] == 8192
        assert data["active_mb"] == 1024
        assert data["free_mb"] == 8192 - 1024
        assert data["leases"][0]["engine_id"] == "ollama"

    def test_whisper_vision_llm_coexistence_scenario(self):
        """The spec scenario: Whisper + Vision + LLM never OOM-crash."""
        coord, calls = make(budget=8192)
        coord.acquire("ears", "whisper", 2000, now=1.0)
        coord.acquire("eyes", "vision", 2000, now=2.0)
        llm = coord.acquire("ollama", "llm-8b", 5000, now=3.0)
        assert ("ears", "whisper") in calls  # LRU evicted honestly
        assert coord.active_mb == 7000
        assert llm.lease_id in {l.lease_id for l in coord.leases}

    def test_invalid_budget(self):
        with pytest.raises(ValueError):
            VramCoordinator(0)

    def test_invalid_size(self):
        coord, _ = make()
        with pytest.raises(ValueError):
            coord.acquire("e", "m", 0)
