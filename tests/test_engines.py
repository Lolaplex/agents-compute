import pytest

from agents_compute.engines import (
    ENGINE_SPECS,
    probe_engine,
    probe_engines,
)


@pytest.fixture(autouse=True)
def no_audio_siblings(monkeypatch):
    """Deterministic audio probe: pretend neither sibling is installed."""
    import agents_compute.engines as engines

    monkeypatch.setattr(engines, "_importable", lambda module: False)


def spec_for(engine_id):
    return next(s for s in ENGINE_SPECS if s.id == engine_id)


class TestCatalog:
    def test_eureka_capabilities(self):
        caps = spec_for("eureka").capabilities
        for cap in ("llm.chat", "vision.detect", "vision.depth", "media.gen.image",
                    "media.gen.video", "media.gen.3d", "media.gen.audio"):
            assert cap in caps

    def test_ollama_capabilities(self):
        caps = spec_for("ollama").capabilities
        assert "llm.chat" in caps and "llm.embed" in caps and "vision.vlm" in caps

    def test_lmstudio_capabilities(self):
        caps = spec_for("lmstudio").capabilities
        assert "llm.chat" in caps and "llm.embed" in caps
        assert "vision.vlm" not in caps

    def test_cactus_capabilities(self):
        caps = spec_for("cactus").capabilities
        assert "llm.chat" in caps and "llm.tiny" in caps

    def test_audio_capabilities(self):
        caps = spec_for("local-audio").capabilities
        assert caps == ["audio.stt", "audio.tts"]

    def test_default_ports(self):
        assert spec_for("eureka").base_url == "http://127.0.0.1:9932"
        assert spec_for("ollama").base_url == "http://127.0.0.1:11434"
        assert spec_for("lmstudio").base_url == "http://127.0.0.1:1234"
        assert spec_for("cactus").base_url == "http://127.0.0.1:8080"


class TestProbing:
    def test_offline_engine_unreachable(self, fake_http):
        status = probe_engine(spec_for("eureka"), http_get_fn=fake_http)
        assert not status.reachable
        assert status.models == []

    def test_mock_eureka_online(self, fake_http):
        fake_http.register("http://127.0.0.1:9932/v1/status", {"ok": True})
        status = probe_engine(spec_for("eureka"), http_get_fn=fake_http)
        assert status.reachable
        assert "vision.detect" in status.capabilities

    def test_mock_ollama_models_extracted(self, fake_http):
        fake_http.register(
            "http://127.0.0.1:11434/api/tags",
            {"models": [{"name": "llama3.1:8b"}, {"name": "qwen2.5:7b"}]},
        )
        status = probe_engine(spec_for("ollama"), http_get_fn=fake_http)
        assert status.reachable
        assert status.models == ["llama3.1:8b", "qwen2.5:7b"]

    def test_mock_lmstudio_openai_shape(self, fake_http):
        fake_http.register(
            "http://127.0.0.1:1234/v1/models",
            {"data": [{"id": "local-model"}]},
        )
        status = probe_engine(spec_for("lmstudio"), http_get_fn=fake_http)
        assert status.models == ["local-model"]

    def test_probe_engines_returns_all_specs(self, fake_http):
        statuses = probe_engines(http_get_fn=fake_http)
        ids = {s.id for s in statuses}
        assert ids == {"eureka", "ollama", "lmstudio", "cactus", "local-audio"}

    def test_probe_engines_mixed_inventory(self, fake_http):
        fake_http.register("http://127.0.0.1:9932/v1/status", {"ok": True})
        fake_http.register("http://127.0.0.1:11434/api/tags", {"models": []})
        statuses = probe_engines(http_get_fn=fake_http)
        by_id = {s.id: s for s in statuses}
        assert by_id["eureka"].reachable
        assert by_id["ollama"].reachable
        assert not by_id["lmstudio"].reachable
        assert not by_id["cactus"].reachable

    def test_endpoint_override(self, fake_http):
        fake_http.register("http://127.0.0.1:9999/v1/status", {"ok": True})
        statuses = probe_engines(
            endpoints={"eureka": "http://127.0.0.1:9999"}, http_get_fn=fake_http,
        )
        by_id = {s.id: s for s in statuses}
        assert by_id["eureka"].reachable
        assert by_id["eureka"].base_url == "http://127.0.0.1:9999"

    def test_capabilities_preserved_when_offline(self, fake_http):
        status = probe_engine(spec_for("eureka"), http_get_fn=fake_http)
        assert "media.gen.image" in status.capabilities  # honest inventory even offline


class TestAudioProbe:
    def test_audio_unavailable_without_siblings(self):
        status = probe_engine(spec_for("local-audio"))
        assert not status.reachable

    def test_audio_capabilities_when_importable(self, monkeypatch):
        import agents_compute.engines as engines

        monkeypatch.setattr(engines, "_importable", lambda module: True)
        status = probe_engine(spec_for("local-audio"))
        assert status.reachable
        assert set(status.capabilities) == {"audio.stt", "audio.tts"}

    def test_stt_only(self, monkeypatch):
        import agents_compute.engines as engines

        monkeypatch.setattr(
            engines, "_importable", lambda module: module == "agents_ears",
        )
        status = probe_engine(spec_for("local-audio"))
        assert status.reachable
        assert status.capabilities == ["audio.stt"]
