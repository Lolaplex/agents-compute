import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    cache = tmp_path / "compute-cache"
    monkeypatch.setenv("AGENTS_COMPUTE_CACHE", str(cache))
    return cache


@pytest.fixture
def offline_http(monkeypatch):
    """Guarantee no real sockets: default http_get_fn returns None."""
    from agents_compute import engines

    monkeypatch.setattr(engines, "default_http_get", lambda url, timeout=1.5: None)
    return engines


@pytest.fixture
def fake_http():
    """Programmable loopback HTTP: map url-prefix -> payload."""
    table = {}

    def register(url, payload):
        table[url] = payload

    def get(url, timeout=1.5):
        return table.get(url)

    get.register = register
    return get
