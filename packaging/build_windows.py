"""
Build & package ZeroSheen standalone Windows x64 executable + redistributable ZIP.

Outputs:
  - dist/ZeroSheen/ZeroSheen.exe  (fast-booting --onedir bundle, dynamically linked for LGPL compliance)
  - dist/ZeroSheen-v<version>-Windows-x64.zip  (ready to upload directly to GitHub Releases)
  - dist/ZeroSheen-v<version>-Windows-x64.zip.sha256
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from zerosheen import __version__


WINDOWS_README = f"""ZeroSheen v{__version__} — Offline AI Audio Artifact Cleaner & Mastering Workstation
================================================================================

HOW TO RUN (WINDOWS)
1. Extract (unzip) this ENTIRE folder first — do not launch ZeroSheen.exe from
   inside the Windows ZIP preview window.
2. Double-click ZeroSheen.exe inside the extracted ZeroSheen folder.
3. Because ZeroSheen is a free, unsigned open-source app, Windows SmartScreen
   may show "Windows protected your PC" on first launch. Click "More info" ->
   "Run anyway" to open it.

PRIVACY & OFFLINE OPERATION
- 100% offline processing on your own PC. No accounts, no uploads, no telemetry.

SOURCE CODE & LICENSING
- ZeroSheen source code (MIT License): https://github.com/acidicpinknoise/zerosheen
- Third-party open-source notices & LGPL dynamic-relinking libraries live in
  THIRD_PARTY_NOTICES.md and the licenses/ folder alongside this file.
"""

LGPL3_NOTICE = """PySide6 / Qt 6 (LGPL-3.0) Notice
================================
ZeroSheen uses PySide6 (Qt for Python) under the GNU Lesser General Public
License v3.0 (LGPL-3.0).

In compliance with LGPL-3.0:
- Qt6 / PySide6 libraries are dynamically linked and kept as separate shared
  libraries inside `_internal/PySide6/`, allowing users to replace or relink
  them with a compatible modified version.
- Official Qt / PySide6 source code is available at:
  https://download.qt.io/official_releases/qt/
  https://code.qt.io/cgit/pyside/pyside-setup.git/
- Full LGPL-3.0 license text: https://www.gnu.org/licenses/lgpl-3.0.txt
- ZeroSheen source code (MIT): https://github.com/acidicpinknoise/zerosheen
"""


def _collect_third_party_licenses(out_dir: Path) -> None:
    lic_dir = out_dir / "licenses"
    lic_dir.mkdir(parents=True, exist_ok=True)

    # 1. ZeroSheen MIT + Third-Party Notices + Windows Quickstart
    shutil.copy2(ROOT / "LICENSE", out_dir / "LICENSE.txt")
    shutil.copy2(ROOT / "THIRD_PARTY_NOTICES.md", out_dir / "THIRD_PARTY_NOTICES.md")
    (out_dir / "README-WINDOWS.txt").write_text(WINDOWS_README, encoding="utf-8")
    (lic_dir / "PySide6-LGPL-3.0-NOTICE.txt").write_text(LGPL3_NOTICE, encoding="utf-8")

    # 2. Copy bundled LGPL/BSD license texts from installed packages
    try:
        import _soundfile_data
        sf_copy = Path(_soundfile_data.__file__).parent / "COPYING"
        if sf_copy.exists():
            shutil.copy2(sf_copy, lic_dir / "libsndfile-LGPL-2.1.txt")
    except Exception:
        pass

    for dist_name, target_name in [
        ("lameenc", "lameenc-LGPL-2.1.txt"),
        ("soundfile", "soundfile-BSD-3-Clause.txt"),
        ("sounddevice", "sounddevice-MIT.txt"),
        ("miniaudio", "miniaudio-MIT.txt"),
    ]:
        try:
            dist = importlib.metadata.distribution(dist_name)
            for rel in dist.files or []:
                rel_s = str(rel).upper()
                if "LICENSE" in rel_s or "COPYING" in rel_s:
                    src = Path(dist.locate_file(rel))
                    if src.is_file():
                        shutil.copy2(src, lic_dir / target_name)
                        break
        except Exception:
            pass


def _create_zip(src_folder: Path, zip_path: Path) -> None:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file_path in sorted(src_folder.rglob("*")):
            if file_path.is_file():
                arcname = Path("ZeroSheen") / file_path.relative_to(src_folder)
                zf.write(file_path, arcname.as_posix())


def main() -> int:
    skip_build = "--skip-build" in sys.argv
    icon_file = ROOT / "assets" / "zerosheen.ico"
    if not icon_file.exists():
        subprocess.check_call([sys.executable, str(ROOT / "packaging" / "generate_icon.py")])

    if not skip_build:
        cmd = [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            str(ROOT / "packaging" / "zerosheen.spec"),
        ]
        print("Running:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=str(ROOT))

    dist_dir = ROOT / "dist" / "ZeroSheen"
    exe_path = dist_dir / "ZeroSheen.exe"
    if not exe_path.exists():
        raise FileNotFoundError(f"Expected built executable missing: {exe_path}")

    _collect_third_party_licenses(dist_dir)

    # Verify the compiled ZeroSheen.exe actually launches, warms DSP, & loads all audio DLLs!
    print("Running packaged ZeroSheen.exe smoke verification...", flush=True)
    smoke_log = ROOT / "build" / "exe_smoke.log"
    smoke_log.parent.mkdir(parents=True, exist_ok=True)
    if smoke_log.exists():
        smoke_log.unlink()
    smoke = subprocess.run(
        [str(exe_path), "--smoke-exit", f"--smoke-log={smoke_log}"],
        cwd=str(dist_dir),
        capture_output=True,
        text=True,
        timeout=90,
    )
    log_txt = smoke_log.read_text(encoding="utf-8").strip() if smoke_log.exists() else ""
    if smoke.returncode != 0 or "EXE_SMOKE_OK:" not in log_txt:
        print("SMOKE_LOG:\n" + log_txt)
        print("STDOUT:", smoke.stdout)
        print("STDERR:", smoke.stderr)
        raise RuntimeError(f"ZeroSheen.exe smoke verification failed (rc={smoke.returncode})")
    ok_line = [ln for ln in log_txt.splitlines() if "EXE_SMOKE_OK:" in ln][-1]
    print(f"Smoke verification passed! ({ok_line})", flush=True)

    zip_name = f"ZeroSheen-v{__version__}-Windows-x64.zip"
    zip_path = ROOT / "dist" / zip_name
    print(f"Creating {zip_path} ...", flush=True)
    _create_zip(dist_dir, zip_path)

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sha_path = zip_path.with_suffix(".zip.sha256")
    sha_path.write_text(f"{sha256}  {zip_name}\n", encoding="utf-8")

    folder_mb = sum(f.stat().st_size for f in dist_dir.rglob("*") if f.is_file()) / 1048576.0
    zip_mb = zip_path.stat().st_size / 1048576.0
    print(f"BUILD_OK: {exe_path} (uncompressed={folder_mb:.1f} MB)")
    print(f"ZIP_OK  : {zip_path} ({zip_mb:.1f} MB, SHA256={sha256[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
