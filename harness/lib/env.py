"""Cross-platform environment & tool discovery for Open Scenes.

Loads `.env` from the repository root (without overriding explicit shell env vars)
and resolves Chrome/Chromium, Blender, Python, optional SSH GPU worker, MPFB data,
and Cloudflare R2 / remote asset URLs in a machine-agnostic way.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_ENV_LOADED = False


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    """Load key=value pairs from `.env` into os.environ (setdefault only)."""
    global _ENV_LOADED
    env_path = path or (ROOT / ".env")
    loaded: dict[str, str] = {}
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            if k:
                os.environ.setdefault(k, v)
                loaded[k] = v
    _ENV_LOADED = True
    return loaded


def ensure_env() -> None:
    if not _ENV_LOADED:
        load_dotenv()


def get_worker() -> tuple[str | None, str]:
    """Return `(worker_ssh_target, remote_repo_dir)`.

    When `SCENE_WORKER` is unset/empty, returns `(None, ...)` meaning heavy GPU
    stages execute locally on this machine. Set `SCENE_WORKER=user@host` (in `.env`
    or shell) to dispatch heavy stages to a remote CUDA worker over SSH.
    """
    ensure_env()
    worker = (os.environ.get("SCENE_WORKER") or "").strip() or None
    wroot = (os.environ.get("SCENE_WORKER_DIR") or "projects/open-scenes").strip()
    return worker, wroot


def find_chrome() -> str:
    """Locate Chrome / Chromium binary across macOS, Linux, and Windows."""
    ensure_env()
    env_val = (os.environ.get("CHROME") or os.environ.get("CHROME_BIN") or "").strip()
    if env_val and Path(env_val).exists():
        return env_val
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(
        "Chrome/Chromium not found. Install Chrome or set CHROME=/path/to/chrome in .env."
    )


def find_blender(prefer_repo_wrapper: bool = False) -> str:
    """Locate Blender binary across macOS, Linux, and Windows."""
    ensure_env()
    env_val = (os.environ.get("BLENDER_BIN") or os.environ.get("BLENDER") or "").strip()
    if env_val and Path(env_val).exists():
        return env_val
    repo_wrapper = ROOT / "blender" / "run"
    candidates = []
    if prefer_repo_wrapper:
        candidates.append(str(repo_wrapper))
    candidates.extend([
        "/Applications/Blender.app/Contents/MacOS/Blender",
        shutil.which("blender"),
        str(repo_wrapper),
        r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
        r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
    ])
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise FileNotFoundError(
        "Blender not found. Install Blender 4.2+/5.2 or set BLENDER_BIN=/path/to/blender in .env."
    )


def find_python() -> str:
    """Locate the project virtualenv Python if present, else current interpreter."""
    ensure_env()
    env_val = (os.environ.get("SCENE_PYTHON") or "").strip()
    if env_val and Path(env_val).exists():
        return env_val
    for rel in (".venv/bin/python", ".venv/Scripts/python.exe"):
        p = ROOT / rel
        if p.exists():
            return str(p)
    return sys.executable


def find_mpfb_data_dir() -> Path:
    """Locate Blender MPFB2 extension data dir without hardcoding a username."""
    ensure_env()
    env_val = (os.environ.get("MPFB_DATA_DIR") or "").strip()
    if env_val:
        return Path(env_val)
    home = Path.home()
    roots = [
        home / ".config" / "blender",
        home / "Library" / "Application Support" / "Blender",
        home / "AppData" / "Roaming" / "Blender Foundation" / "Blender",
    ]
    for base in roots:
        if not base.exists():
            continue
        for ver_dir in sorted(base.iterdir(), reverse=True):
            cand = ver_dir / "extensions" / ".user" / "blender_org" / "mpfb" / "data"
            if cand.exists():
                return cand
    return home / ".config" / "blender" / "5.2" / "extensions" / ".user" / "blender_org" / "mpfb" / "data"


def get_assets_base_url() -> str:
    ensure_env()
    return (os.environ.get("ASSETS_BASE_URL") or "https://open-scenes.ege-017.workers.dev").rstrip("/")
