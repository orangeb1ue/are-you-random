"""Cross-platform pinned dataset acquisition & SHA-256 verification tool.

Fetches the exact upstream commits recorded in configs/data_manifest.json without
redistributing raw participant logs inside this repository.

Usage:
  python scripts/download_data.py                     # Clone/checkout pinned commits & verify SHA-256
  python scripts/download_data.py --verify-only       # Only verify already-present data/external/
  python scripts/download_data.py --local-mirror DIR  # Copy/clone from a local mirror directory
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "data_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def run_git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=False,
    )


def verify_dataset(ds_key: str, ds_cfg: dict, root: Path) -> tuple[bool, list[str]]:
    target_dir = root / ds_cfg["target_dir"]
    issues: list[str] = []
    if not target_dir.exists():
        return False, [f"[{ds_key}] Directory missing: {target_dir}"]

    # Check git HEAD if .git exists
    if (target_dir / ".git").exists():
        res = run_git(["rev-parse", "HEAD"], cwd=target_dir)
        actual_sha = res.stdout.strip()
        if res.returncode == 0 and actual_sha != ds_cfg["commit"]:
            issues.append(
                f"[{ds_key}] Commit mismatch: expected {ds_cfg['commit']}, found {actual_sha}"
            )

    for rel_path, spec in ds_cfg["files"].items():
        fp = target_dir / rel_path
        if not fp.exists():
            issues.append(f"[{ds_key}] Missing required file: {rel_path}")
            continue
        actual_size = fp.stat().st_size
        if actual_size != int(spec["size_bytes"]):
            issues.append(
                f"[{ds_key}] Size mismatch for {rel_path}: expected {spec['size_bytes']}, got {actual_size}"
            )
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != spec["sha256"].lower():
            issues.append(
                f"[{ds_key}] SHA-256 mismatch for {rel_path}: expected {spec['sha256']}, got {actual_hash}"
            )
    return len(issues) == 0, issues


def fetch_dataset(
    ds_key: str,
    ds_cfg: dict,
    root: Path,
    local_mirror: Path | None = None,
    force: bool = False,
) -> bool:
    target_dir = root / ds_cfg["target_dir"]
    target_dir.parent.mkdir(parents=True, exist_ok=True)

    if target_dir.exists():
        ok, issues = verify_dataset(ds_key, ds_cfg, root)
        if ok:
            print(f"[OK] {ds_key}: already present and verified at pinned commit {ds_cfg['commit'][:12]}.")
            return True
        if not force:
            print(f"[WARN] {ds_key}: existing directory does NOT match pinned version:")
            for msg in issues:
                print(f"       {msg}")
            print("       Refusing to overwrite existing data automatically. Pass --force to replace.")
            return False
        print(f"[INFO] {ds_key}: --force specified; removing mismatched directory {target_dir}")
        shutil.rmtree(target_dir)

    clone_src = ds_cfg["repo_url"]
    if local_mirror is not None:
        mirror_candidate = local_mirror / ds_key
        if mirror_candidate.exists():
            clone_src = str(mirror_candidate)
            print(f"[INFO] {ds_key}: cloning from local mirror {clone_src}")

    print(f"[FETCH] {ds_key}: cloning {clone_src} -> {target_dir}")
    # Preserve the pinned bytes (upstream mixes LF and CRLF), regardless of global Git settings.
    res = run_git(["clone", "--config", "core.autocrlf=false", "--no-checkout", clone_src, str(target_dir)])
    if res.returncode != 0:
        # Fallback: copy directly if local mirror is a plain folder without .git
        if local_mirror is not None and (local_mirror / ds_key).exists():
            shutil.copytree(local_mirror / ds_key, target_dir)
        else:
            print(f"[ERROR] git clone failed for {ds_key}:\n{res.stderr}", file=sys.stderr)
            return False
    else:
        co = run_git(["-c", "core.autocrlf=false", "checkout", ds_cfg["commit"]], cwd=target_dir)
        if co.returncode != 0:
            # Try fetching the pinned commit explicitly (in case shallow mirror)
            run_git(["fetch", "origin", ds_cfg["commit"]], cwd=target_dir)
            co = run_git(["-c", "core.autocrlf=false", "checkout", ds_cfg["commit"]], cwd=target_dir)
            if co.returncode != 0:
                print(f"[ERROR] git checkout {ds_cfg['commit']} failed:\n{co.stderr}", file=sys.stderr)
                return False

    ok, issues = verify_dataset(ds_key, ds_cfg, root)
    if not ok:
        print(f"[ERROR] Verification failed after fetch for {ds_key}:", file=sys.stderr)
        for msg in issues:
            print(f"        {msg}", file=sys.stderr)
        return False

    print(f"[OK] {ds_key}: verified pinned commit {ds_cfg['commit'][:12]} and all SHA-256 checksums.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify pinned RPS research datasets.")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing files without downloading.")
    parser.add_argument("--local-mirror", type=Path, default=None, help="Optional directory containing local clones of hm_rps_public and rps-dyads.")
    parser.add_argument("--force", action="store_true", help="Replace existing mismatched dataset directory.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root directory.")
    args = parser.parse_args()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    all_ok = True
    for ds_key, ds_cfg in manifest["datasets"].items():
        if args.verify_only:
            ok, issues = verify_dataset(ds_key, ds_cfg, args.root)
            if ok:
                print(f"[OK] {ds_key}: verified ({ds_cfg['commit'][:12]}, {len(ds_cfg['files'])} files).")
            else:
                all_ok = False
                for msg in issues:
                    print(f"[FAIL] {msg}", file=sys.stderr)
        else:
            if not fetch_dataset(ds_key, ds_cfg, args.root, local_mirror=args.local_mirror, force=args.force):
                all_ok = False

    if not all_ok:
        print("\n[DATA] One or more dataset checks failed.", file=sys.stderr)
        return 1
    print("\n[DATA] All pinned datasets are present and SHA-256 verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
