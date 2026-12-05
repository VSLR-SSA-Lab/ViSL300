#!/usr/bin/env python3
"""Check downloaded ViSL300 archives or extracted files against the release SHA-256 lists.

    python scripts/verify_download.py DOWNLOAD_DIR              # checks .tar archives or extracted tree in DOWNLOAD_DIR
    python scripts/verify_download.py DOWNLOAD_DIR --archives   # explicitly checks checksums/SHA256SUMS_archives.txt
    python scripts/verify_download.py DIR --sums FILE [FILE ...]

Each line of a checksum list is '<sha256>  <relative path or filename>'.
Depth archives and files are skipped automatically when depth data are not present.
Exit code is 0 if every checked file matches, 1 if any file is missing or differs, and 2 if no list is found.
"""
import argparse
import hashlib
import sys
from pathlib import Path
from typing import Optional


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse(sums: Path):
    for line in sums.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            yield digest.lower(), name.strip().lstrip("*")


def _resolve_archive(base: Path, name: str) -> Optional[Path]:
    candidates = [
        base / name,
        base / "data" / name,
        base / "data" / "official" / "rgb" / name,
        base / "data" / "official" / "depth" / name,
        base / "data" / "official" / "skeleton" / name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def verify(sums: Path):
    base = sums.parent.parent if sums.parent.name == "checksums" else sums.parent
    is_archive_list = sums.name == "SHA256SUMS_archives.txt"
    has_depth_tree = (base / "official" / "depth").is_dir() or (base / "depth").is_dir()
    has_depth_archives = any(
        any((base / sub).glob("*_depth_*.tar"))
        for sub in (".", "data", "data/official/depth")
        if (base / sub).is_dir()
    )
    ok = bad = missing = skipped = 0
    for digest, name in parse(sums):
        if is_archive_list:
            p = _resolve_archive(base, name)
            if p is None:
                if "_depth_" in name and not has_depth_archives:
                    skipped += 1
                else:
                    missing += 1
                    print(f"MISSING  {name}  (archive not found)")
                continue
        else:
            p = base / name
            if not p.is_file():
                if "/depth/" in "/" + name and not has_depth_tree:
                    skipped += 1
                else:
                    missing += 1
                    print(f"MISSING  {name}  (file not found)")
                continue
        if sha256(p) == digest:
            ok += 1
        else:
            bad += 1
            print(f"MISMATCH {name}  (checksum mismatch)")
    return ok, bad, missing, skipped


def _discover_lists(root: Path, archives_only: bool):
    checksum_dir = root / "checksums"
    if archives_only:
        lists = []
        for fn in ("SHA256SUMS_archives.txt", "SHA256SUMS_metadata.txt"):
            p = checksum_dir / fn
            if p.is_file():
                lists.append(p)
        return lists or sorted(root.glob("SHA256SUMS_archives.txt"))

    if (root / "official").is_dir():
        lists = []
        for fn in (
            "SHA256SUMS_metadata.txt",
            "SHA256SUMS_files_rgb.txt",
            "SHA256SUMS_files_depth_skeleton.txt",
        ):
            p = checksum_dir / fn
            if p.is_file():
                lists.append(p)
        if lists:
            return lists

    if (checksum_dir / "SHA256SUMS_archives.txt").is_file() or (root / "data").is_dir():
        lists = []
        for fn in ("SHA256SUMS_archives.txt", "SHA256SUMS_metadata.txt"):
            p = checksum_dir / fn
            if p.is_file():
                lists.append(p)
        if lists:
            return lists

    return sorted(root.glob("SHA256SUMS*.txt")) + sorted(checksum_dir.glob("SHA256SUMS_*.txt"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="folder with the downloaded archives or extracted files")
    ap.add_argument("--archives", action="store_true", help="check downloaded .tar archives against checksums/SHA256SUMS_archives.txt")
    ap.add_argument("--sums", type=Path, nargs="+", help="checksum lists to use instead of automatic discovery")
    args = ap.parse_args()
    lists = args.sums or _discover_lists(args.root, args.archives)
    if not lists:
        print(
            f"no checksum list found in {args.root}; expected checksums/SHA256SUMS_*.txt, or pass --sums FILE [FILE ...]"
        )
        return 2
    failed = False
    for s in lists:
        ok, bad, missing, skipped = verify(s)
        print(f"{s.name}: ok={ok} mismatch={bad} missing={missing} skipped_depth={skipped}")
        failed |= bool(bad or missing)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
