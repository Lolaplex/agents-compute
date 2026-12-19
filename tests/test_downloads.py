import hashlib

import pytest

from agents_compute.downloads import (
    CATALOG,
    ChecksumMismatchError,
    DownloadCancelledError,
    DownloadManager,
    DownloadSpec,
    UnknownDownloadError,
    sha256_file,
)


def spec(download_id="pack", sha256="", size=1024, url="https://x.test/pack.bin"):
    return DownloadSpec(id=download_id, name="Pack", url=url, sha256=sha256,
                        size_bytes=size, kind="stt")


def payload_bytes(n=4096):
    return bytes((i % 251 for i in range(n)))


def make_fetch(content: bytes, *, chunk_delay=None):
    """fetch_fn writing deterministic content with progress callbacks."""
    def fetch(url, dest, progress, is_cancelled):
        done = 0
        total = len(content)
        with open(dest, "wb") as fh:
            step = max(1, total // 4)
            for off in range(0, total, step):
                if is_cancelled():
                    raise RuntimeError("cancelled in flight")
                chunk = content[off:off + step]
                fh.write(chunk)
                done += len(chunk)
                progress(done, total, done / total * 100.0)
    return fetch


def manager(tmp_path, catalog=None, **kwargs):
    return DownloadManager(tmp_path / "cache", catalog=catalog or [spec()], **kwargs)


class TestCatalog:
    def test_spec_entries(self):
        ids = {s.id for s in CATALOG}
        assert "cactus-runtime" in ids
        assert "faster-whisper-small" in ids
        assert "sherpa-onnx-kws" in ids
        assert "sherpa-onnx-asr" in ids
        assert "local-tts-pack" in ids
        assert "vosk-wake-word" in ids

    def test_kinds_covered(self):
        kinds = {s.kind for s in CATALOG}
        assert {"runtime", "stt", "kws", "tts", "wake-word"} <= kinds

    def test_serializes(self):
        data = CATALOG[0].to_dict()
        for key in ("id", "name", "url", "sha256", "size_bytes", "kind"):
            assert key in data


class TestDownload:
    def test_progress_reported_monotonically(self, tmp_path):
        content = payload_bytes(4096)
        events = []
        mgr = manager(tmp_path, fetch_fn=make_fetch(content))
        rec = mgr.download("pack", progress=lambda d, t, p: events.append((d, t, p)))
        assert rec.state == "installed"
        assert len(events) >= 2
        dones = [e[0] for e in events]
        assert dones == sorted(dones)
        assert events[-1][1] == len(content)
        assert events[-1][2] == pytest.approx(100.0)

    def test_checksum_pass(self, tmp_path):
        content = payload_bytes()
        good = hashlib.sha256(content).hexdigest()
        mgr = manager(tmp_path, catalog=[spec(sha256=good)], fetch_fn=make_fetch(content))
        rec = mgr.download("pack")
        assert rec.state == "installed"
        assert rec.verified
        assert (mgr.cache_dir / "pack.bin").read_bytes() == content

    def test_checksum_mismatch_rejects_and_deletes(self, tmp_path):
        content = payload_bytes()
        wrong = hashlib.sha256(b"other content entirely").hexdigest()
        mgr = manager(tmp_path, catalog=[spec(sha256=wrong)], fetch_fn=make_fetch(content))
        with pytest.raises(ChecksumMismatchError) as err:
            mgr.download("pack")
        assert err.value.download_id == "pack"
        # fail closed: neither temp nor final artifact survives
        assert not (mgr.cache_dir / "pack.bin").exists()
        assert not (mgr.cache_dir / ".pack.part").exists()
        assert mgr.record("pack").state == "failed"

    def test_cancel(self, tmp_path):
        content = payload_bytes(8192)
        mgr = manager(tmp_path, fetch_fn=make_fetch(content))
        mgr.cancel("pack")
        with pytest.raises(DownloadCancelledError):
            mgr.download("pack")
        assert mgr.record("pack").state == "cancelled"
        assert not (mgr.cache_dir / "pack.bin").exists()

    def test_cancel_midflight(self, tmp_path):
        content = payload_bytes(8192)
        calls = []

        def fetch(url, dest, progress, is_cancelled):
            with open(dest, "wb") as fh:
                fh.write(content[:100])
                mgr.cancel("pack")  # cancel after first bytes written
                assert is_cancelled()
                raise RuntimeError("aborted")

        mgr = manager(tmp_path, fetch_fn=fetch)
        with pytest.raises(DownloadCancelledError):
            mgr.download("pack")
        assert mgr.record("pack").state == "cancelled"

    def test_fetch_failure_marks_failed(self, tmp_path):
        def boom(url, dest, progress, is_cancelled):
            raise ConnectionError("network down")

        mgr = manager(tmp_path, fetch_fn=boom)
        with pytest.raises(ConnectionError):
            mgr.download("pack")
        assert mgr.record("pack").state == "failed"
        assert not (mgr.cache_dir / ".pack.part").exists()

    def test_unknown_id(self, tmp_path):
        mgr = manager(tmp_path, fetch_fn=make_fetch(b"x"))
        with pytest.raises(UnknownDownloadError):
            mgr.download("nope")

    def test_no_checksum_means_unverified_install(self, tmp_path):
        mgr = manager(tmp_path, fetch_fn=make_fetch(payload_bytes()))
        rec = mgr.download("pack")
        assert rec.state == "installed"
        assert not rec.verified


class TestCheckRunnable:
    def test_runnable_after_install(self, tmp_path):
        content = payload_bytes()
        good = hashlib.sha256(content).hexdigest()
        mgr = manager(tmp_path, catalog=[spec(sha256=good)], fetch_fn=make_fetch(content))
        mgr.download("pack")
        result = mgr.check_runnable("pack")
        assert result["runnable"] is True
        assert result["kind"] == "stt"

    def test_not_installed(self, tmp_path):
        mgr = manager(tmp_path, fetch_fn=make_fetch(b"x"))
        result = mgr.check_runnable("pack")
        assert result["runnable"] is False
        assert "not installed" in result["error"]

    def test_verify_runnable_fn_invoked(self, tmp_path):
        content = payload_bytes()
        seen = []

        def verify(download_id, path):
            seen.append((download_id, path.exists()))
            return True

        mgr = manager(tmp_path, fetch_fn=make_fetch(content), verify_runnable_fn=verify)
        mgr.download("pack")
        result = mgr.check_runnable("pack")
        assert result["runnable"] is True
        assert seen == [("pack", True)]

    def test_verify_runnable_fn_failure_honest(self, tmp_path):
        content = payload_bytes()
        mgr = manager(
            tmp_path, fetch_fn=make_fetch(content),
            verify_runnable_fn=lambda download_id, path: "binary crashes on load",
        )
        mgr.download("pack")
        result = mgr.check_runnable("pack")
        assert result["runnable"] is False
        assert "crashes" in result["error"]

    def test_corrupted_post_install_detected(self, tmp_path):
        content = payload_bytes()
        good = hashlib.sha256(content).hexdigest()
        mgr = manager(tmp_path, catalog=[spec(sha256=good)], fetch_fn=make_fetch(content))
        mgr.download("pack")
        (mgr.cache_dir / "pack.bin").write_bytes(b"tampered")
        result = mgr.check_runnable("pack")
        assert result["runnable"] is False
        assert "checksum" in result["error"]


class TestListRemove:
    def test_list_states(self, tmp_path):
        mgr = manager(tmp_path, fetch_fn=make_fetch(payload_bytes()))
        entries = mgr.list()
        assert entries[0]["state"] == "idle"
        mgr.download("pack")
        entries = mgr.list()
        assert entries[0]["state"] == "installed"
        assert entries[0]["path"]

    def test_remove(self, tmp_path):
        mgr = manager(tmp_path, fetch_fn=make_fetch(payload_bytes()))
        mgr.download("pack")
        assert mgr.remove("pack")
        assert mgr.list()[0]["state"] == "idle"
        assert not mgr.remove("pack")

    def test_sha256_file_helper(self, tmp_path):
        content = payload_bytes()
        path = tmp_path / "x.bin"
        path.write_bytes(content)
        assert sha256_file(path) == hashlib.sha256(content).hexdigest()
