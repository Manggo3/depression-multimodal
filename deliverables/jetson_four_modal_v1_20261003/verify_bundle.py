"""Verify the SHA-256 manifest for the four-modality delivery bundle."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Iterable, Tuple


BUFFER_SIZE = 8 * 1024 * 1024


def iter_manifest_entries(manifest_path: Path) -> Iterable[Tuple[str, Path]]:
    """Yield expected hashes and relative file paths from a SHA-256 manifest.

    Args:
        manifest_path: Path to the checksum manifest.

    Yields:
        Pairs containing the expected lowercase hash and relative path.

    Raises:
        ValueError: If a non-empty manifest line is malformed.
    """
    for line_number, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("  ", maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Malformed manifest line {line_number}: {raw_line}")
        yield parts[0].lower(), Path(parts[1])


def sha256_file(path: Path) -> str:
    """Calculate a file SHA-256 digest using bounded memory.

    Args:
        path: File to hash.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(BUFFER_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Verify every file listed in checksums.sha256.

    Returns:
        Zero when all files match; otherwise one.
    """
    bundle_root = Path(__file__).resolve().parent
    manifest_path = bundle_root / "checksums.sha256"
    if not manifest_path.exists():
        print(f"[ERROR] Missing manifest: {manifest_path}")
        return 1

    failures = 0
    checked = 0
    for expected_hash, relative_path in iter_manifest_entries(manifest_path):
        checked += 1
        target = bundle_root / relative_path
        if not target.is_file():
            print(f"[MISSING] {relative_path.as_posix()}")
            failures += 1
            continue
        actual_hash = sha256_file(target)
        if actual_hash != expected_hash:
            print(f"[MISMATCH] {relative_path.as_posix()}")
            failures += 1
            continue
        print(f"[OK] {relative_path.as_posix()}")

    if failures:
        print(f"Verification failed: {failures}/{checked} files failed")
        return 1
    print(f"Verification passed: {checked} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
