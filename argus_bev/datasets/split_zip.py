"""Minimal reader for multi-part ("spanned/split") zip archives: ``name.z01 ... name.zNN + name.zip``.

Python's :mod:`zipfile` refuses multi-disk archives and ``zip -s 0`` / ``7z`` may not be installed, so
this reads the (ZIP64) central directory from the last part and maps every member's
``(disk, offset)`` onto the concatenation of the parts. Members are verified by CRC-32.
Only *stored* and *deflate* members are supported (all STF archives use these).
"""

from __future__ import annotations

import bisect
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Iterator


class SplitZipError(ValueError):
    pass


def archive_parts(zip_path: str | Path) -> list[Path]:
    """All parts in disk order (``.z01`` .. ``.zNN`` then ``.zip``); raises if one is missing."""
    zip_path = Path(zip_path)
    parts = sorted(zip_path.parent.glob(zip_path.stem + ".z[0-9][0-9]"), key=lambda p: int(p.suffix[2:]))
    for i, p in enumerate(parts, 1):
        if int(p.suffix[2:]) != i:
            raise SplitZipError(f"missing part .z{i:02d} for {zip_path}")
    if not zip_path.is_file():
        raise SplitZipError(f"missing final part {zip_path}")
    return parts + [zip_path]


class _Concat:
    """Read-only random access over the concatenation of several files."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        self.sizes = [p.stat().st_size for p in paths]
        self.starts = [0]
        for s in self.sizes:
            self.starts.append(self.starts[-1] + s)
        self._fh: dict[int, BinaryIO] = {}

    def _f(self, i: int) -> BinaryIO:
        if i not in self._fh:
            self._fh[i] = open(self.paths[i], "rb")
        return self._fh[i]

    def read_at(self, offset: int, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            i = bisect.bisect_right(self.starts, offset) - 1
            if i >= len(self.paths):
                raise SplitZipError("read past end of archive")
            f = self._f(i)
            f.seek(offset - self.starts[i])
            chunk = f.read(min(n, self.starts[i + 1] - offset))
            if not chunk:
                raise SplitZipError("unexpected end of part")
            out += chunk
            offset += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def close(self) -> None:
        for f in self._fh.values():
            f.close()


@dataclass(frozen=True)
class Member:
    name: str
    method: int
    crc: int
    comp_size: int
    size: int
    offset: int          # global offset of the local file header

    @property
    def is_dir(self) -> bool:
        return self.name.endswith("/")


class SplitZip:
    def __init__(self, zip_path: str | Path) -> None:
        self.parts = archive_parts(zip_path)
        self.data = _Concat(self.parts)
        self.members = self._central_directory()

    def __enter__(self) -> "SplitZip":
        return self

    def __exit__(self, *exc: object) -> None:
        self.data.close()

    def _global(self, disk: int, off: int) -> int:
        if disk >= len(self.parts):
            raise SplitZipError(f"disk {disk} out of range ({len(self.parts)} parts)")
        return self.data.starts[disk] + off

    def _central_directory(self) -> list[Member]:
        last = len(self.parts) - 1
        size = self.data.sizes[last]
        tail = self.data.read_at(self.data.starts[last] + max(0, size - 65557), min(size, 65557))
        pos = tail.rfind(b"PK\x05\x06")
        if pos < 0:
            raise SplitZipError("end of central directory not found")
        (_, _disk, cd_disk, _n_here, n_total, cd_size, cd_off, _clen) = struct.unpack("<IHHHHIIH", tail[pos:pos + 22])
        if 0xFFFF in (cd_disk, n_total) or 0xFFFFFFFF in (cd_size, cd_off):
            loc = tail.rfind(b"PK\x06\x07", 0, pos)
            if loc < 0:
                raise SplitZipError("ZIP64 locator not found")
            _, z64_disk, z64_off, _ = struct.unpack("<IIQI", tail[loc:loc + 20])
            rec = self.data.read_at(self._global(z64_disk, z64_off), 56)
            if rec[:4] != b"PK\x06\x06":
                raise SplitZipError("bad ZIP64 end record")
            (_, _, _, _, _disk, cd_disk, _n_here, n_total, cd_size, cd_off) = struct.unpack("<IQHHIIQQQQ", rec)
        cd = self.data.read_at(self._global(cd_disk, cd_off), cd_size)
        members, p = [], 0
        for _ in range(n_total):
            if cd[p:p + 4] != b"PK\x01\x02":
                raise SplitZipError("bad central directory entry")
            (method, crc, csize, usize, nlen, xlen, clen, disk, loff) = struct.unpack(
                "<6xH4xIIIHHHH6xI", cd[p + 4:p + 46])   # after signature: made, need, flags | method ...
            name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
            extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
            q = 0
            while q + 4 <= len(extra):
                hid, hlen = struct.unpack("<HH", extra[q:q + 4])
                if hid == 1:     # ZIP64: present only for fields saturated in the fixed record
                    vals, r = extra[q + 4:q + 4 + hlen], 0
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if loff == 0xFFFFFFFF:
                        loff = struct.unpack("<Q", vals[r:r + 8])[0]; r += 8
                    if disk == 0xFFFF:
                        disk = struct.unpack("<I", vals[r:r + 4])[0]
                q += 4 + hlen
            members.append(Member(name, method, crc, csize, usize, self._global(disk, loff)))
            p += 46 + nlen + xlen + clen
        return members

    def read(self, m: Member) -> bytes:
        hdr = self.data.read_at(m.offset, 30)
        if hdr[:4] != b"PK\x03\x04":
            raise SplitZipError(f"{m.name}: bad local header")
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        raw = self.data.read_at(m.offset + 30 + nlen + xlen, m.comp_size)
        if m.method == 0:
            out = raw
        elif m.method == 8:
            out = zlib.decompress(raw, -15)
        else:
            raise SplitZipError(f"{m.name}: unsupported compression method {m.method}")
        if len(out) != m.size or (zlib.crc32(out) & 0xFFFFFFFF) != m.crc:
            raise SplitZipError(f"{m.name}: CRC/size mismatch")
        return out

    def files(self) -> Iterator[Member]:
        return (m for m in self.members if not m.is_dir)


def safe_member_path(dest: Path, name: str) -> Path:
    """Resolve a member name under ``dest``; rejects absolute paths and ``..`` (zip-slip)."""
    pp = PurePosixPath(name)
    if pp.is_absolute() or ".." in pp.parts or not pp.parts:
        raise SplitZipError(f"unsafe member path {name!r}")
    return dest.joinpath(*pp.parts)
