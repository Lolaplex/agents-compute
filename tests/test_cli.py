import json
import subprocess
import sys

import pytest

from agents_compute.__main__ import help_json, main


def run_cli(*argv):
    return subprocess.run(
        [sys.executable, "-m", "agents_compute", *argv],
        capture_output=True, text=True, timeout=30,
    )


class TestHelpJson:
    def test_subprocess_contract(self):
        proc = run_cli("--help-json")
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert data["name"] == "agents-compute"
        assert data["version"]
        for verb in ("probe", "resolve", "vram", "downloads", "status", "serve"):
            assert verb in data["commands"], verb
            assert data["commands"][verb]["side_effects"] == "read-only"

    def test_contract_note_present(self):
        data = help_json()
        assert data["contract"]["field"] == "side_effects"

    def test_no_mutation_verbs(self):
        """Inventory verbs are read-only; the only write path is the
        explicit downloads --download flag, never a bare verb."""
        data = help_json()
        for name, cmd in data["commands"].items():
            assert cmd["side_effects"] == "read-only", name


class TestProbeCli:
    def test_probe_json(self):
        proc = run_cli("probe")
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert data["ok"]
        assert data["hardware"]["cpu_cores"] >= 1
        assert "recommended_tier" in data["hardware"]
        ids = {e["id"] for e in data["engines"]}
        assert {"eureka", "ollama", "lmstudio", "cactus", "local-audio"} <= ids

    def test_status_rollup(self):
        proc = run_cli("status")
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert data["ok"]
        assert "engines_reachable" in data
        assert "capabilities_local" in data


class TestResolveCli:
    def test_missing_capability_exit_1(self):
        proc = run_cli("resolve", "vision.detect", "--privacy", "local_only")
        # no real eureka on the dev host either way — but force local_only
        data = json.loads(proc.stdout)
        if proc.returncode == 0:
            pytest.skip("a real eureka engine is running on this host")
        assert data["error"] in {"missing_capability", "policy_blocked"}

    def test_local_only_blocks_cloud(self):
        proc = run_cli(
            "resolve", "quantum.entangle", "--privacy", "local_only",
            "--cloud", "openrouter:quantum.entangle",
        )
        assert proc.returncode == 1
        data = json.loads(proc.stdout)
        assert data["error"] == "policy_blocked"

    def test_hybrid_routes_cloud(self):
        proc = run_cli(
            "resolve", "quantum.entangle", "--privacy", "hybrid",
            "--cloud", "openrouter:quantum.entangle",
        )
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert data["decision"]["tier"] == 2
        assert data["decision"]["engine_id"] == "openrouter"


class TestVramCli:
    def test_vram_status(self):
        proc = run_cli("vram", "--budget", "4096")
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert data["budget_mb"] == 4096
        assert data["leases"] == []


class TestDownloadsCli:
    def test_catalog(self):
        proc = run_cli("downloads", "--catalog")
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        ids = {s["id"] for s in data["catalog"]}
        assert "cactus-runtime" in ids
        assert "vosk-wake-word" in ids

    def test_list_state(self):
        proc = run_cli("downloads")
        assert proc.returncode == 0
        data = json.loads(proc.stdout)
        assert data["ok"]
        states = {d["id"]: d["state"] for d in data["downloads"]}
        assert set(states) >= {"cactus-runtime", "faster-whisper-small"}
        assert all(s in {"idle", "installed"} for s in states.values())

    def test_verify_not_installed(self):
        proc = run_cli("downloads", "--verify", "cactus-runtime")
        data = json.loads(proc.stdout)
        if data.get("error") == "not installed":
            assert proc.returncode == 1
        else:
            assert "runnable" in data  # host may actually have it installed

    def test_verify_unknown(self):
        proc = run_cli("downloads", "--verify", "no-such-id")
        assert proc.returncode == 2


def test_no_args_prints_help(capsys):
    rc = main([])
    assert rc == 2
    assert "usage" in capsys.readouterr().out.lower()
