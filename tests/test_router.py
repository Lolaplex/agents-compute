import pytest

from agents_compute.engines import EngineStatus, probe_engines
from agents_compute.router import (
    ComputeRouter,
    MissingCapabilityError,
    PolicyBlockedError,
)


def status(engine_id, reachable, capabilities, base_url=None):
    kind = {"eureka": "eureka", "cactus": "cactus"}.get(engine_id, "other")
    return EngineStatus(
        id=engine_id, kind=kind,
        base_url=base_url if base_url is not None else f"http://127.0.0.1:9/{engine_id}",
        reachable=reachable, capabilities=list(capabilities),
    )


class TestLocalRouting:
    def test_vision_detect_routes_to_eureka_when_online(self):
        router = ComputeRouter(engines=[status("eureka", True, ["vision.detect", "llm.chat"])])
        decision = router.resolve("vision.detect")
        assert decision.engine_id == "eureka"
        assert decision.tier == 1  # local private mid
        assert decision.capability == "vision.detect"

    def test_media_gen_image_routes_to_eureka_when_online(self):
        router = ComputeRouter(engines=[status("eureka", True, ["media.gen.image"])])
        decision = router.resolve("media.gen.image")
        assert decision.engine_id == "eureka"
        assert decision.tier in (0, 1)

    def test_offline_engine_not_routed(self):
        router = ComputeRouter(engines=[status("eureka", False, ["vision.detect"])])
        with pytest.raises(MissingCapabilityError):
            router.resolve("vision.detect")

    def test_tiny_capability_is_tier0(self):
        router = ComputeRouter(engines=[status("cactus", True, ["llm.tiny"])])
        decision = router.resolve("llm.tiny")
        assert decision.tier == 0


class TestMissingCapability:
    def test_missing_raises_loud_error(self):
        router = ComputeRouter(engines=[])
        with pytest.raises(MissingCapabilityError) as err:
            router.resolve("vision.detect")
        assert err.value.capability == "vision.detect"
        assert "eureka" in err.value.candidate_engines
        assert err.value.install_hint  # non-empty install guidance

    def test_install_hint_names_remediation(self):
        router = ComputeRouter(engines=[status("eureka", False, ["vision.detect"])])
        with pytest.raises(MissingCapabilityError) as err:
            router.resolve("vision.detect")
        assert "9932" in err.value.install_hint or "Eureka" in err.value.install_hint

    def test_no_silent_fallback_for_unknown_capability(self):
        router = ComputeRouter(engines=[status("eureka", True, ["llm.chat"])])
        with pytest.raises(MissingCapabilityError):
            router.resolve("quantum.entangle")

    def test_error_serializes(self):
        try:
            ComputeRouter(engines=[]).resolve("vision.detect")
        except MissingCapabilityError as exc:
            data = exc.to_dict()
            assert data["error"] == "missing_capability"
            assert data["capability"] == "vision.detect"


class TestPrivacyPolicy:
    def test_local_only_blocks_cloud_with_policy_error(self):
        router = ComputeRouter(engines=[])
        with pytest.raises(PolicyBlockedError) as err:
            router.resolve(
                "llm.chat",
                privacy="local_only",
                cloud_providers={"openrouter": ["llm.chat"]},
            )
        assert err.value.privacy_policy == "local_only"
        assert "openrouter" in err.value.reason

    def test_local_only_blocks_even_when_cloud_configured(self):
        # cloud key present but local engine missing → strictly refused
        router = ComputeRouter(engines=[status("ollama", False, ["llm.chat"])])
        with pytest.raises(PolicyBlockedError):
            router.resolve(
                "llm.chat",
                privacy="local_only",
                cloud_providers={"anthropic": ["llm.chat"]},
            )

    def test_local_only_missing_capability_when_no_cloud(self):
        router = ComputeRouter(engines=[])
        with pytest.raises(MissingCapabilityError):
            router.resolve("vision.detect", privacy="local_only")

    def test_local_only_still_routes_locally(self):
        router = ComputeRouter(engines=[status("eureka", True, ["vision.detect"])])
        decision = router.resolve("vision.detect", privacy="local_only")
        assert decision.engine_id == "eureka"

    def test_hybrid_routes_to_cloud_tier2(self):
        router = ComputeRouter(engines=[])
        decision = router.resolve(
            "llm.chat", privacy="hybrid",
            cloud_providers={"openrouter": ["llm.chat"]},
        )
        assert decision.tier == 2
        assert decision.engine_id == "openrouter"

    def test_hybrid_prefers_local_over_cloud(self):
        router = ComputeRouter(engines=[status("ollama", True, ["llm.chat"])])
        decision = router.resolve(
            "llm.chat", privacy="hybrid",
            cloud_providers={"openrouter": ["llm.chat"]},
        )
        assert decision.engine_id == "ollama"
        assert decision.tier == 1

    def test_preferred_tier_excludes_cloud(self):
        router = ComputeRouter(engines=[])
        with pytest.raises(PolicyBlockedError):
            router.resolve(
                "llm.chat", privacy="hybrid", preferred_tier=1,
                cloud_providers={"openrouter": ["llm.chat"]},
            )

    def test_unknown_policy_rejected(self):
        router = ComputeRouter(engines=[])
        with pytest.raises(ValueError):
            router.resolve("llm.chat", privacy="whatever")

    def test_policy_blocked_serializes(self):
        try:
            ComputeRouter(engines=[]).resolve(
                "llm.chat", privacy="local_only",
                cloud_providers={"x": ["llm.chat"]},
            )
        except PolicyBlockedError as exc:
            data = exc.to_dict()
            assert data["error"] == "policy_blocked"


class TestLiveInventoryRouting:
    def test_routing_from_probed_inventory(self, monkeypatch):
        import agents_compute.engines as engines

        monkeypatch.setattr(engines, "_importable", lambda module: False)

        def fake_get(url, timeout=1.5):
            if url == "http://127.0.0.1:9932/v1/status":
                return {"ok": True}
            return None

        statuses = probe_engines(http_get_fn=fake_get)
        router = ComputeRouter(engines=statuses)
        assert router.resolve("vision.detect").engine_id == "eureka"
        assert router.resolve("media.gen.image").engine_id == "eureka"
        with pytest.raises(MissingCapabilityError):
            router.resolve("llm.embed", privacy="local_only")
