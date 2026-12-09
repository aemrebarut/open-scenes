#!/usr/bin/env python3
"""Fetch the Persian Prince character from Meshy (v2 text-to-3d: preview → refine with PBR).

Usage:  python3 tools/fetch_meshy_prince.py [--force] [--timeout SECONDS]

Writes to scenes/04-pop-dungeon/assets/meshy_prince/ (gitignored):
  tasks.json     preview / refine task ids, so a rerun resumes instead of re-spending credits
  prince.glb     refined, PBR-textured model
  base_color.png, normal.png, roughness.png, metallic.png   (whichever Meshy returns)
  source.json    {"source": "meshy" | "fallback", "reason": ..., ...} — read by build_pop_prince_blender.py

Any Meshy failure (no key, HTTP error, FAILED task, > --timeout) writes source.json with
"source": "fallback" and exits 0, so tools/build_pop_prince_blender.py sculpts a procedural prince
and the pipeline never blocks. MESHY_API_KEY is read from the repo .env (or the environment) and is
never printed or written anywhere.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scenes/04-pop-dungeon/assets/meshy_prince"
API = "https://api.meshy.ai/openapi/v2/text-to-3d"


def env_files():
    """This checkout's .env, then the main checkout's (git worktrees share .git but not .env)."""
    files = [ROOT / ".env"]
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        files.append(Path(common).parent / ".env")
    except (OSError, subprocess.CalledProcessError):
        pass
    return files


PROMPT = (
    "Full-body stylized-realistic young Persian prince, game character, standing in a clean A-pose, "
    "arms straight and angled down away from the body, legs straight, feet slightly apart, facing forward. "
    "Athletic slim build, tan skin, short dark hair with a thin cloth headband, no hat, no turban. "
    "Loose white long-sleeve tunic shirt with a short open white vest, crimson silk waist sash, "
    "baggy cream harem trousers tucked into brown leather boots. No weapon, no cape, nothing in the hands."
)
TEXTURE_PROMPT = (
    "Clean hand-painted realistic textures: white linen tunic and vest with subtle stitching, deep crimson "
    "silk sash, cream cotton trousers, worn brown leather boots, warm tan skin, dark hair. Even neutral lighting."
)
PREVIEW = {
    "mode": "preview", "prompt": PROMPT, "ai_model": "latest", "pose_mode": "a-pose",
    "topology": "triangle", "should_remesh": True, "target_polycount": 16000,
}
REFINE = {"mode": "refine", "enable_pbr": True, "texture_prompt": TEXTURE_PROMPT}
MAPS = ("base_color", "normal", "roughness", "metallic")
REQUIRED_MAPS = ("base_color",)


def meshy_cache_problem(info, out=OUT):
    """None if `info` (source.json) describes a complete Meshy download in `out`, else what is missing.
    Shared with build_pop_prince_blender.py so both sides agree on what a usable cache is."""
    if info.get("source") != "meshy":
        return "source is not meshy"
    glb = out / info.get("glb", "prince.glb")
    if not glb.is_file() or glb.stat().st_size == 0:
        return f"{glb.name} missing"
    maps = info.get("maps") or {}
    for name in REQUIRED_MAPS:
        if name not in maps:
            return f"no {name} map"
    for name, rel in maps.items():
        if not (out / rel).is_file() or (out / rel).stat().st_size == 0:
            return f"{name} map file {rel} missing"
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Authenticated calls never follow redirects: urllib would copy the Authorization header to the
    redirect target, whatever its origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError(f"Meshy API answered HTTP {code} redirect; refusing to forward credentials")


def api_key():
    if os.environ.get("MESHY_API_KEY"):
        return os.environ["MESHY_API_KEY"]
    for path in env_files():
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k.strip().removeprefix("export ").strip() == "MESHY_API_KEY":
                return v.strip().strip("\"'")
    return None


class Meshy:
    def __init__(self, key):
        self._headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self._opener = urllib.request.build_opener(_NoRedirect)

    def _call(self, url, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers, method="POST" if data else "GET")
        try:
            with self._opener.open(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:   # status only: the body could echo the submitted credential
            raise RuntimeError(f"Meshy API HTTP {e.code}") from None

    def create(self, body):
        res = self._call(API, body)
        task_id = res.get("result") or res.get("id")
        if not task_id:
            raise RuntimeError(f"Meshy create returned no task id: {list(res)}")
        return task_id

    def wait(self, task_id, deadline, label):
        last = None
        while True:
            task = self._call(f"{API}/{task_id}")
            status, progress = task.get("status"), task.get("progress", 0)
            if (status, progress) != last:
                print(f"[meshy] {label} {task_id}: {status} {progress}%", flush=True)
                last = (status, progress)
            if status == "SUCCEEDED":
                return task
            if status in ("FAILED", "CANCELED", "EXPIRED"):
                raise RuntimeError(f"{label} task {status}")
            if time.time() > deadline:
                raise TimeoutError(f"{label} task still {status} at timeout")
            time.sleep(8)


def download(url, path):
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(path)
    return path.stat().st_size


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def fetch(timeout, force):
    key = api_key()
    if not key:
        raise RuntimeError("MESHY_API_KEY not found in environment or .env")
    meshy = Meshy(key)
    tasks_path = OUT / "tasks.json"
    tasks = {} if force or not tasks_path.is_file() else json.loads(tasks_path.read_text())
    deadline = time.time() + timeout

    if not tasks.get("preview"):
        tasks = {"preview": meshy.create(PREVIEW)}
        write_json(tasks_path, tasks)
    meshy.wait(tasks["preview"], deadline, "preview")
    if not tasks.get("refine"):
        tasks["refine"] = meshy.create({**REFINE, "preview_task_id": tasks["preview"]})
        write_json(tasks_path, tasks)
    task = meshy.wait(tasks["refine"], deadline, "refine")

    out = task.get("output") or {}
    glb_url = (task.get("model_urls") or out.get("model_urls") or {}).get("glb")
    if not glb_url:
        raise RuntimeError("refine task has no glb url")
    print(f"[meshy] prince.glb {download(glb_url, OUT / 'prince.glb') / 1e6:.1f} MB")
    maps = {}  # asset downloads are pre-signed URLs fetched without the Authorization header
    for entry in task.get("texture_urls") or out.get("texture_urls") or []:
        for name in MAPS:
            if entry.get(name) and name not in maps:
                maps[name] = f"{name}.png"
                print(f"[meshy] {name}.png {download(entry[name], OUT / maps[name]) / 1e6:.1f} MB")
    info = {"source": "meshy", "preview_task": tasks["preview"], "refine_task": tasks["refine"],
            "glb": "prince.glb", "maps": maps, "prompt": PROMPT, "texture_prompt": TEXTURE_PROMPT}
    problem = meshy_cache_problem(info)
    if problem:
        raise RuntimeError(f"refine result incomplete: {problem}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="ignore the cache and start new Meshy tasks")
    ap.add_argument("--timeout", type=float, default=600, help="give up on Meshy after this many seconds")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    src_path = OUT / "source.json"

    if not args.force and src_path.is_file():
        cached = json.loads(src_path.read_text())
        problem = meshy_cache_problem(cached)
        if problem is None:
            print(f"[meshy] cached: {OUT.relative_to(ROOT)}/prince.glb (refine task {cached.get('refine_task')})")
            return 0
        if cached.get("source") == "meshy":   # tasks.json resumes the finished tasks: re-download, no re-spend
            print(f"[meshy] cache incomplete ({problem}); re-fetching")
    try:
        info = fetch(args.timeout, args.force)
    except Exception as e:  # noqa: BLE001 — any failure means fall back, never block the pipeline
        reason = f"{type(e).__name__}: {e}"
        key = api_key()
        info = {"source": "fallback", "reason": reason.replace(key, "***") if key else reason}
        print(f"[meshy] FAILED → Blender sculpted fallback will be used ({info['reason']})", file=sys.stderr)
    info["fetched_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json(src_path, info)
    print(f"[meshy] source = {info['source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
