import json

import pytest

from agents_compute.mcp_server import (
    compute_downloads_list,
    compute_download_verify,
    compute_probe,
    compute_resolve,
    compute_vram_status,
    mcp,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    import agents_compute.engines as engines

    monkeypatch.setattr(engines, "default_http_get", lambda url, timeout=1.5: None)
    monkeypatch.setattr(engines, "_importable", lambda module: False)


class TestToolSurface:
    def test_exactly_five_compute_tools(self):
        expected = {
            "compute_probe", "compute_resolve", "compute_vram_status",
            "compute_downloads_list", "compute_download_verify",
        }
        assert set(mcp._tools) == expected


class TestComputeProbe:
    def test_shape(self):
        result = json.loads(compute_probe())
        assert result["ok"]
        assert "hardware" in result
        assert "engines" in result
        ids = {e["id"] for e in result["engines"]}
        assert "eureka" in ids


class TestComputeResolve:
    def test_missing_capability_error_payload(self):
        result = json.loads(compute_resolve("vision.detect", privacy="local_only"))
        assert not result["ok"]
        assert result["error"] == "missing_capability"
        assert result["install_hint"]

    def test_unknown_capability_honest_error(self):
        result = json.loads(compute_resolve("quantum.entangle", privacy="hybrid"))
        assert not result["ok"]
        assert "error" in result


class TestVramStatus:
    def test_shape(self):
        result = json.loads(compute_vram_status(budget_mb=4096))
        assert result["ok"]
        assert result["budget_mb"] == 4096
        assert result["leases"] == []


class TestDownloadsTools:
    def test_list(self):
        result = json.loads(compute_downloads_list())
        assert result["ok"]
        ids = {d["id"] for d in result["downloads"]}
        assert "cactus-runtime" in ids
        assert "vosk-wake-word" in ids

    def test_verify_unknown(self):
        result = json.loads(compute_download_verify("nope"))
        assert not result["ok"]
        assert "unknown" in result["error"]

    def test_verify_known_not_installed(self):
        result = json.loads(compute_download_verify("faster-whisper-small"))
        assert "runnable" in result
