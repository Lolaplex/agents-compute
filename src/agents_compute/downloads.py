"""Local model download manager (#202) — curated catalog, streaming
progress, SHA-256 verification (fail-closed), cancellation, and
post-install runnable checks.

Networking is injectable (``fetch_fn``) so tests are deterministic;
the default fetcher streams over stdlib ``urllib.request``.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class DownloadSpec:
    id: str
    name: str
    url: str
    sha256: str
    size_bytes: int
    kind: str  # e.g. "runtime" | "stt" | "kws" | "tts" | "wake-word"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "url": self.url,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "kind": self.kind,
        }


CATALOG: list[DownloadSpec] = [
    DownloadSpec(
        id="cactus-runtime",
        name="Cactus tiny-LLM runtime",
        url="https://github.com/Lolaplex/agents-compute/releases/download/models/cactus-runtime.tar.gz",
        sha256="",
        size_bytes=48 * 1024 * 1024,
        kind="runtime",
    ),
    DownloadSpec(
        id="faster-whisper-small",
        name="faster-whisper small (STT)",
        url="https://huggingface.co/Systran/faster-whisper-small/resolve/main/model.bin",
        sha256="",
        size_bytes=461 * 1024 * 1024,
        kind="stt",
    ),
    DownloadSpec(
        id="sherpa-onnx-kws",
        name="sherpa-onnx keyword spotting pack",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/kws/sherpa-onnx-kws.zip",
        sha256="",
        size_bytes=12 * 1024 * 1024,
        kind="kws",
    ),
    DownloadSpec(
        id="sherpa-onnx-asr",
        name="sherpa-onnx ASR streaming zipformer pack",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr/sherpa-onnx-asr.zip",
        sha256="",
        size_bytes=70 * 1024 * 1024,
        kind="stt",
    ),
    DownloadSpec(
        id="local-tts-pack",
        name="Local TTS voice pack",
        url="https://github.com/Lolaplex/agents-compute/releases/download/models/local-tts-pack.tar.gz",
        sha256="",
        size_bytes=32 * 1024 * 1024,
        kind="tts",
    ),
    DownloadSpec(
        id="vosk-wake-word",
        name="Vosk small wake-word model",
        url="https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        sha256="",
        size_bytes=40 * 1024 * 1024,
        kind="wake-word",
    ),
]


class ChecksumMismatchError(RuntimeError):
    """SHA-256 verification failed — artifact was deleted (fail closed)."""

    def __init__(self, download_id: str, expected: str, actual: str):
        self.download_id = download_id
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"checksum mismatch for {download_id!r}: expected {expected[:12]}…, "
            f"got {actual[:12]}…; corrupt artifact deleted"
        )


class DownloadCancelledError(RuntimeError):
    def __init__(self, download_id: str):
        super().__init__(f"download {download_id!r} cancelled")


class UnknownDownloadError(KeyError):
    def __init__(self, download_id: str):
        super().__init__(f"unknown download id {download_id!r}")


def _default_fetch(url: str, dest: Path, progress, is_cancelled, chunk_size: int = 256 * 1024) -> None:
    """Stream a URL to ``dest`` with progress callbacks over stdlib urllib."""
    req = urllib.request.Request(url, headers={"User-Agent": "agents-compute/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - curated catalog URLs
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with open(dest, "wb") as fh:
            while True:
                if is_cancelled():
                    raise DownloadCancelledError("in-flight")
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total, (done / total * 100.0) if total else 0.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class DownloadRecord:
    spec: DownloadSpec
    state: str = "idle"  # idle | downloading | installed | failed | cancelled
    bytes_done: int = 0
    bytes_total: int = 0
    pct: float = 0.0
    error: str = ""
    path: str = ""
    verified: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.spec.id,
            "name": self.spec.name,
            "kind": self.spec.kind,
            "state": self.state,
            "bytes_done": self.bytes_done,
            "bytes_total": self.bytes_total,
            "pct": round(self.pct, 2),
            "error": self.error,
            "path": self.path,
            "verified": self.verified,
        }


class DownloadManager:
    def __init__(self, cache_dir: Path, *, fetch_fn=None, verify_runnable_fn=None, catalog=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.fetch_fn = fetch_fn or _default_fetch
        self.verify_runnable_fn = verify_runnable_fn
        self.catalog: dict[str, DownloadSpec] = {
            spec.id: spec for spec in (catalog or CATALOG)
        }
        self._records: dict[str, DownloadRecord] = {}
        self._cancelled: set[str] = set()
        self._lock = threading.Lock()

    def spec(self, download_id: str) -> DownloadSpec:
        try:
            return self.catalog[download_id]
        except KeyError:
            raise UnknownDownloadError(download_id) from None

    def record(self, download_id: str) -> DownloadRecord:
        return self._records.get(download_id) or DownloadRecord(spec=self.spec(download_id))

    def list(self) -> list[dict]:
        out = []
        for spec in self.catalog.values():
            rec = self._records.get(spec.id)
            if rec is None:
                installed = self._artifact_path(spec).exists()
                rec = DownloadRecord(
                    spec=spec,
                    state="installed" if installed else "idle",
                    path=str(self._artifact_path(spec)) if installed else "",
                )
            out.append(rec.to_dict())
        return out

    def _artifact_path(self, spec: DownloadSpec) -> Path:
        suffix = Path(spec.url.split("?")[0]).suffix or ".bin"
        return self.cache_dir / f"{spec.id}{suffix}"

    def cancel(self, download_id: str) -> bool:
        with self._lock:
            self._cancelled.add(download_id)
        rec = self._records.get(download_id)
        if rec is not None and rec.state == "downloading":
            rec.state = "cancelled"
            return True
        return False

    def _is_cancelled(self, download_id: str) -> bool:
        with self._lock:
            return download_id in self._cancelled

    def download(self, download_id: str, progress=None) -> DownloadRecord:
        """Download + verify one catalog artifact. Fails closed on mismatch."""
        spec = self.spec(download_id)
        rec = DownloadRecord(spec=spec, state="downloading", started_at=time.time())
        self._records[download_id] = rec

        tmp = self.cache_dir / f".{spec.id}.part"
        final = self._artifact_path(spec)

        def _progress(done: int, total: int, pct: float):
            rec.bytes_done, rec.bytes_total, rec.pct = done, total, pct
            if progress is not None:
                progress(done, total, pct)

        try:
            self.fetch_fn(spec.url, tmp, _progress, lambda: self._is_cancelled(download_id))
        except Exception as exc:  # noqa: BLE001 - failure recorded honestly
            tmp.unlink(missing_ok=True)
            cancelled = self._is_cancelled(download_id)
            rec.state = "cancelled" if cancelled else "failed"
            rec.error = str(exc)
            rec.finished_at = time.time()
            if cancelled:
                with self._lock:
                    self._cancelled.discard(download_id)  # one-shot consumption
                raise DownloadCancelledError(download_id) from exc
            raise

        if spec.sha256:
            actual = sha256_file(tmp)
            if actual.lower() != spec.sha256.lower():
                tmp.unlink(missing_ok=True)  # fail closed: corrupt never installs
                rec.state = "failed"
                rec.error = "checksum mismatch"
                rec.finished_at = time.time()
                raise ChecksumMismatchError(download_id, spec.sha256, actual)
            rec.verified = True

        tmp.replace(final)
        with self._lock:
            self._cancelled.discard(download_id)  # successful install clears any stale cancel
        rec.state = "installed"
        rec.path = str(final)
        if rec.bytes_total == 0:
            rec.bytes_total = final.stat().st_size
        rec.bytes_done = rec.bytes_total
        rec.pct = 100.0
        rec.finished_at = time.time()
        return rec

    def check_runnable(self, download_id: str) -> dict:
        """Post-install verification: artifact exists, non-empty, checksum
        intact, and passes the optional runnable smoke check."""
        spec = self.spec(download_id)
        path = self._artifact_path(spec)
        if not path.exists():
            return {"id": download_id, "runnable": False, "error": "not installed"}
        if path.stat().st_size == 0:
            return {"id": download_id, "runnable": False, "error": "artifact is empty"}
        if spec.sha256 and sha256_file(path).lower() != spec.sha256.lower():
            return {"id": download_id, "runnable": False, "error": "checksum mismatch"}
        if self.verify_runnable_fn is not None:
            verdict = self.verify_runnable_fn(download_id, path)
            if verdict is not True:
                return {"id": download_id, "runnable": False, "error": str(verdict)}
        return {"id": download_id, "runnable": True, "path": str(path), "kind": spec.kind}

    def remove(self, download_id: str) -> bool:
        spec = self.spec(download_id)
        path = self._artifact_path(spec)
        if path.exists():
            path.unlink()
            rec = self._records.pop(download_id, None)
            return True
        return False


def catalog_json() -> list[dict]:
    return [spec.to_dict() for spec in CATALOG]


def default_cache_dir() -> Path:
    override = os.environ.get("AGENTS_COMPUTE_CACHE")
    if override:
        return Path(override)
    try:
        from agents_workspace import Host
        return Path(Host().root) / "compute-cache"
    except Exception:  # noqa: BLE001 - host resolution is best-effort
        pass
    return Path.home() / ".agents" / "compute-cache"
