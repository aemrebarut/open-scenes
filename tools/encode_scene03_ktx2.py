#!/usr/bin/env python3
"""Offline KTX2 (UASTC + Zstd + pre-baked mipmaps) encoder for Scene 03H Highland.

Produces two sibling GPU-compressed tiers from the 101 PBR textures in scenes/03-forest-house/:
  1. scenes/03-forest-house/ktx2/      — Full native resolution (Desktop BC7/ASTC 4x4, 4x VRAM cut, 0% visual loss)
  2. scenes/03-forest-house/ktx2_mob/  — Mobile-capped (512px–1024px ASTC/BC7, ~40x VRAM cut, <30 MB total download)
And writes scenes/03-forest-house/ktx2/manifest.json for automatic lookup by web/ktx2_loader.js.

Usage:
  python3 tools/encode_scene03_ktx2.py [--toktx /tmp/ktx-cli/toktx] [--workers 8]
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCENE_PREFIX = "scenes/03-forest-house/"

# Textures that MUST remain exact uncompressed PNG/JPG (16-bit depth, CPU getImageData masks, exact plate)
SKIP_SUBSTRINGS = (
    "depth16.png",
    "cottage_gbuf_depth.png",
    "cottage_gbuf_nrm.png",
    "cottage_gbuf_mat.png",
    "cottage_window_portal_mask.png",
    "splat_rgba.png",
    "wet_ao_rgba.png",
    "botany_ground_ao.png",
    "plate.jpg",
    "plate_clean_deep.jpg",
    "plate_clean_deep_nolight.jpg",
    "megaplants_pine_atlas",
)

# Mobile tier keeps 1024px for hero foreground flora/vehicles/cottage; 512px for everything else
HERO_1024_SUBSTRINGS = (
    "T_lady_highland",
    "T_beech_highland",
    "T_bracken_highland",
    "sitka_sapling",
    "cottage_gbuf_alb",
    "cottage_arch_alb",
    "jeep_pbr_alb",
    "driver_pbr_alb",
)


def find_toktx(explicit: str | None) -> str:
    if explicit and os.path.isfile(explicit):
        return explicit
    for cand in ("/tmp/ktx-cli/toktx", shutil.which("toktx")):
        if cand and os.path.isfile(cand):
            return cand
    raise SystemExit("toktx not found. Install Khronos KTX-Software or pass --toktx.")


def is_normal_map(rel: str) -> bool:
    low = rel.lower()
    return "_nrm." in low or "_n." in low or "normal" in low


def encode_one(toktx: str, src_rel: str, dst_abs: Path, max_dim: int | None, rdo_l: float) -> tuple[str, int]:
    src_abs = ROOT / src_rel
    dst_abs.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_abs) as im:
        w, h = im.size
    cmd = [
        toktx,
        "--t2",
        "--encode", "uastc",
        "--uastc_quality", "1",
        "--uastc_rdo_l", f"{rdo_l:.2f}",
        "--zcmp", "18",
        "--genmipmap",
        "--assign_oetf", "linear",
    ]
    if max_dim and max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        nw = max(4, (int(round(w * scale)) // 4) * 4)
        nh = max(4, (int(round(h * scale)) // 4) * 4)
        cmd += ["--resize", f"{nw}x{nh}"]
    cmd += [str(dst_abs), str(src_abs)]
    if dst_abs.exists() and dst_abs.stat().st_mtime >= src_abs.stat().st_mtime and dst_abs.stat().st_size > 128:
        return str(dst_abs.relative_to(ROOT)), dst_abs.stat().st_size
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"toktx failed for {src_rel}: {r.stderr.strip() or r.stdout.strip()}")
    return str(dst_abs.relative_to(ROOT)), dst_abs.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toktx", default=None)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = ap.parse_args()
    toktx = find_toktx(args.toktx)

    manifest_list = json.loads((ROOT / "deploy/asset_manifest.json").read_text())
    targets = []
    for item in manifest_list:
        p = item if isinstance(item, str) else item.get("key", "")
        if not p.startswith(SCENE_PREFIX):
            continue
        if not p.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        if any(s in p for s in SKIP_SUBSTRINGS):
            continue
        if not (ROOT / p).exists():
            continue
        targets.append(p)

    t0 = time.time()
    jobs = []
    out_map = {}
    for rel in sorted(targets):
        sub = rel[len(SCENE_PREFIX):]
        stem = os.path.splitext(sub)[0] + ".ktx2"
        desk_rel = f"{SCENE_PREFIX}ktx2/{stem}"
        mob_rel = f"{SCENE_PREFIX}ktx2_mob/{stem}"
        out_map[rel] = {"d": desk_rel, "m": mob_rel}
        nrm = is_normal_map(rel)
        mob_max = 1024 if any(h in rel for h in HERO_1024_SUBSTRINGS) else 512
        jobs.append((rel, ROOT / desk_rel, None, 0.8 if nrm else 1.5, "d"))
        jobs.append((rel, ROOT / mob_rel, mob_max, 1.4 if nrm else 2.2, "m"))

    desk_bytes = 0
    mob_bytes = 0
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(encode_one, toktx, rel, dst, mdim, rdo): (rel, tier) for (rel, dst, mdim, rdo, tier) in jobs}
        for f in concurrent.futures.as_completed(futs):
            rel, tier = futs[f]
            out_rel, sz = f.result()
            if tier == "d":
                desk_bytes += sz
            else:
                mob_bytes += sz
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"[{done}/{len(jobs)}] elapsed={time.time()-t0:.1f}s desk={desk_bytes/1e6:.1f}MB mob={mob_bytes/1e6:.1f}MB", flush=True)

    man_path = ROOT / SCENE_PREFIX / "ktx2/manifest.json"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps({
        "version": 1,
        "count": len(out_map),
        "deskBytes": desk_bytes,
        "mobBytes": mob_bytes,
        "files": out_map,
    }, indent=1))
    print(f"DONE: {len(out_map)} textures encoded in {time.time()-t0:.1f}s | Desktop KTX2: {desk_bytes/1e6:.1f} MB | Mobile KTX2: {mob_bytes/1e6:.1f} MB")


if __name__ == "__main__":
    main()
