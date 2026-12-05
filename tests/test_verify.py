import hashlib
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "verify_download.py"


def run(root, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), str(root), *extra], capture_output=True, text=True)


def test_verify_extracted_tree_and_depth_skip(tmp_path):
    (tmp_path / "official/rgb").mkdir(parents=True)
    (tmp_path / "official/skeleton").mkdir(parents=True)
    (tmp_path / "checksums").mkdir()
    f_rgb = tmp_path / "official/rgb/a.avi"
    f_skel = tmp_path / "official/skeleton/a.npz"
    f_rgb.write_bytes(b"abc")
    f_skel.write_bytes(b"xyz")
    h_rgb = hashlib.sha256(b"abc").hexdigest()
    h_skel = hashlib.sha256(b"xyz").hexdigest()
    (tmp_path / "checksums/SHA256SUMS_files_rgb.txt").write_text(f"{h_rgb}  official/rgb/a.avi\n")
    (tmp_path / "checksums/SHA256SUMS_files_depth_skeleton.txt").write_text(
        f"{h_skel}  official/skeleton/a.npz\n{h_rgb}  official/depth/a.dcmp\n"
    )
    r = run(tmp_path)
    assert r.returncode == 0
    assert "SHA256SUMS_files_rgb.txt: ok=1 mismatch=0 missing=0 skipped_depth=0" in r.stdout
    assert "SHA256SUMS_files_depth_skeleton.txt: ok=1 mismatch=0 missing=0 skipped_depth=1" in r.stdout
    f_rgb.write_bytes(b"abd")
    r = run(tmp_path)
    assert r.returncode == 1 and "MISMATCH official/rgb/a.avi" in r.stdout


def test_verify_archives_and_depth_skip(tmp_path):
    (tmp_path / "data/official/rgb").mkdir(parents=True)
    (tmp_path / "checksums").mkdir()
    tar_rgb = tmp_path / "data/official/rgb/visl300_v1_official_rgb_G001.tar"
    tar_rgb.write_bytes(b"tarbytes")
    h_tar = hashlib.sha256(b"tarbytes").hexdigest()
    (tmp_path / "checksums/SHA256SUMS_archives.txt").write_text(
        f"{h_tar}  visl300_v1_official_rgb_G001.tar\n{'0'*64}  visl300_v1_official_depth_G001.tar\n"
    )
    r = run(tmp_path, "--archives")
    assert r.returncode == 0 and "SHA256SUMS_archives.txt: ok=1 mismatch=0 missing=0 skipped_depth=1" in r.stdout
    # Also works via auto-discovery without --archives when official/ is absent
    r2 = run(tmp_path)
    assert r2.returncode == 0 and "SHA256SUMS_archives.txt: ok=1" in r2.stdout


def test_missing_non_depth_archive(tmp_path):
    (tmp_path / "data/official/rgb").mkdir(parents=True)
    (tmp_path / "checksums").mkdir()
    (tmp_path / "checksums/SHA256SUMS_archives.txt").write_text("0" * 64 + "  visl300_v1_official_rgb_G001.tar\n")
    r = run(tmp_path, "--archives")
    assert r.returncode == 1 and "MISSING  visl300_v1_official_rgb_G001.tar" in r.stdout


def test_checksums_metadata(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "official/rgb").mkdir(parents=True)
    (tmp_path / "checksums").mkdir()
    p = tmp_path / "metadata/glosses.csv"
    p.write_text("gloss_id\n1\n", encoding="utf-8")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path / "checksums/SHA256SUMS_metadata.txt").write_text(f"{digest}  metadata/glosses.csv\n")
    r = run(tmp_path)
    assert r.returncode == 0 and "SHA256SUMS_metadata.txt: ok=1" in r.stdout
