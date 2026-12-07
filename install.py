"""Automatic dependency installer for OpenBlender-ExMR-CRT.

Invoked automatically by:
  - OpenBlender's `install_comfyui_aio.bat`
  - OpenBlender's `tools/node_checker.py`
  - ComfyUI-Manager on install/update
  - `py/runtime_compat.py` on first run if any package is missing
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys

# (import_name, pip_spec)
PYPI_PACKAGES: list[tuple[str, str]] = [
    ("smplx", "smplx>=0.1.28"),
    ("lap", "lap>=0.5.12"),
    ("pycolmap", "pycolmap>=3.10.0"),
    ("prettytable", "prettytable>=3.10.0"),
    ("termcolor", "termcolor>=2.4.0"),
    ("yacs", "yacs>=0.1.8"),
    ("roma", "roma>=1.5.0"),
    ("trimesh", "trimesh>=4.0.0"),
    ("ultralytics", "ultralytics>=8.3.0"),
    ("imageio_ffmpeg", "imageio-ffmpeg>=0.5.1"),
]

# Installed with --no-deps so upstream training-only dependencies (chumpy, mmpose, pyrender, etc.)
# do not break Python 3.12+/3.13 embedded environments on Windows.
# Uses GitHub archive ZIP URLs so git.exe is not required at pip install time.
NO_DEPS_PACKAGES: list[tuple[str, str]] = [
    (
        "hamer",
        "https://github.com/geopavlakos/hamer/archive/3a01849f4148352e9260b69bf28b65d1671a4905.zip",
    ),
    (
        "sapiens",
        "https://github.com/facebookresearch/sapiens2/archive/7e5bae88456ac418ff0e58e74106c9fe192055d4.zip",
    ),
]


def _is_installed(import_name: str) -> bool:
    return importlib.util.find_spec(import_name) is not None


def _pip_install(args: list[str]) -> None:
    cmd = [
        sys.executable,
        "-s",
        "-m",
        "pip",
        "install",
        "--break-system-packages",
        "--timeout",
        "120",
        "--retries",
        "3",
        *args,
    ]
    print(f"[OpenBlender-ExMR-CRT] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def install_missing_dependencies() -> bool:
    """Install any missing Python packages into the active Python environment.

    Returns True if anything was installed, False if all dependencies were already present.
    """
    installed_any = False

    missing_pypi = [spec for mod, spec in PYPI_PACKAGES if not _is_installed(mod)]
    if missing_pypi:
        print(f"[OpenBlender-ExMR-CRT] Installing missing PyPI deps: {', '.join(missing_pypi)}", flush=True)
        _pip_install(missing_pypi)
        installed_any = True

    for mod, url in NO_DEPS_PACKAGES:
        if not _is_installed(mod):
            print(f"[OpenBlender-ExMR-CRT] Installing {mod} (--no-deps)...", flush=True)
            _pip_install(["--no-deps", url])
            installed_any = True

    return installed_any


if __name__ == "__main__":
    changed = install_missing_dependencies()
    if not changed:
        print("[OpenBlender-ExMR-CRT] All dependencies already installed.", flush=True)
    else:
        print("[OpenBlender-ExMR-CRT] Dependency installation complete.", flush=True)
