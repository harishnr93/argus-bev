"""Read members of a remote ZIP archive via HTTP range requests (no full download).

KITTI ships each modality as one large ZIP (Velodyne: 28.8 GB). Python's ``zipfile`` only
needs a seekable file object, so a small range-request reader lets us extract a handful of
frames for development and validation without fetching the whole archive.
"""

from __future__ import annotations

import io
import re
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable

USER_AGENT = "argus-bev-dataset-tool/0.1"


class HTTPRangeReader(io.RawIOBase):
    """Seekable, read-only file object backed by HTTP ``Range`` requests."""

    def __init__(self, url: str, timeout: float = 60.0, retries: int = 4) -> None:
        super().__init__()
        self.url, self.timeout, self.retries = url, timeout, retries
        self._pos = 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.headers.get("Accept-Ranges", "").lower() != "bytes":
                raise OSError(f"server does not support byte ranges: {url}")
            self.size = int(resp.headers["Content-Length"])
        self.bytes_fetched = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self.size}[whence]
        self._pos = max(0, base + offset)
        return self._pos

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        if self._pos >= self.size:
            return 0
        end = min(self._pos + len(buffer), self.size) - 1
        data = self._fetch(self._pos, end)
        n = len(data)
        buffer[:n] = data
        self._pos += n
        return n

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if resp.status != 206:
                        raise OSError(f"expected HTTP 206 for a range request, got {resp.status}")
                    data = resp.read()
                    self.bytes_fetched += len(data)
                    return data
            except OSError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2**attempt)
        raise AssertionError("unreachable")


def safe_member_name(name: str, allowed: re.Pattern[str]) -> PurePosixPath | None:
    """Return the member path if it matches ``allowed`` and cannot escape the target directory."""
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not allowed.fullmatch(name):
        return None
    return path


def extract_members(
    archive: zipfile.ZipFile, names: Iterable[str], dest: Path, allowed: re.Pattern[str], overwrite: bool = False
) -> list[Path]:
    """Extract selected members, refusing names outside ``allowed``; skip files already present."""
    written: list[Path] = []
    for name in names:
        rel = safe_member_name(name, allowed)
        if rel is None:
            raise ValueError(f"refusing to extract unexpected archive member {name!r}")
        out = dest / rel
        info = archive.getinfo(name)
        if out.exists() and out.stat().st_size == info.file_size and not overwrite:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".part")
        with archive.open(info) as src, tmp.open("wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        tmp.replace(out)
        written.append(out)
    return written
