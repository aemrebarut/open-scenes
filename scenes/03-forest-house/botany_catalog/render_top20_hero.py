#!/usr/bin/env python3
"""
Re-render the Top-20 Ranked Botany Options from `experiments_108/top20_ranked.json`
at Film-Grade Hero Quality (1600x1066 @ 144 OptiX samples, all 5 lighting & macro views)
across all 5x RTX 4090 GPUs in parallel, then build high-res Real-Photo vs Hero-Render plates!
"""

import argparse
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[3]
CAT_DIR = ROOT / "scenes/03-forest-house/botany_catalog"
STUDIO_PY = CAT_DIR / "blender_botany_studio.py"
GSPLAT_PY = CAT_DIR / "gsplat_relight_render.py"
BLENDER_RUN = ROOT / "blender/run"
HOME = Path.home()


def worker(gpu_id: int, q: queue.Queue, out_root: Path, results: list, lock: threading.Lock):
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            return
        eid = item["id"]
        rank = item["top20_rank"]
        src_cfg = json.loads((CAT_DIR / "experiments_108" / eid / "config.json").read_text())
        cfg = dict(src_cfg)
        cfg["samples"] = 128
        cfg["res_x"] = 1440
        cfg["res_y"] = 960
        cfg["views"] = ["overcast", "macro", "porch_2700k", "headlight_grazing", "sunbreak_backlight"]
        if cfg.get("family") == "F07":
            cfg["views"] = ["overcast", "macro"]

        hdir = out_root / eid
        hdir.mkdir(parents=True, exist_ok=True)
        cfg_p = hdir / "config.json"
        cfg_p.write_text(json.dumps(cfg, indent=2))

        t0 = time.time()
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [str(BLENDER_RUN), "-b"]
        if cfg.get("use_mtree_addon"):
            env["BLENDER_USER_RESOURCES"] = str(HOME / "botany_env/bl-user")
            cmd += ["--addons", "bl_ext.user_default.modular_tree"]
        else:
            cmd += ["--factory-startup"]
        cmd += ["--python-exit-code", "2", "--python", str(STUDIO_PY), "--", "--config", str(cfg_p), "--out", str(hdir)]

        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=420)
        (hdir / "hero.log").write_text(proc.stdout[-6000:])
        ok = (proc.returncode == 0 and (hdir / "meta.json").exists())

        if ok and cfg.get("run_gsplat") and (hdir / "gspl_source.npz").exists():
            gs_env = dict(os.environ)
            gs_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            gs_env["CUDA_HOME"] = str(HOME / "botany_env/toolkit")
            gs_env["TORCH_EXTENSIONS_DIR"] = str(HOME / "botany_env/ext")
            gs_env["PATH"] = f"{HOME}/botany_env/sim/bin:{HOME}/botany_env/toolkit/bin:" + gs_env.get("PATH", "")
            gs_out = hdir / "gsplat"
            subprocess.run([
                str(HOME / "botany_env/sim/bin/python"), str(GSPLAT_PY),
                "--npz", str(hdir / "gspl_source.npz"), "--out", str(gs_out),
                "--device", "cuda:0", "--res", "1440x960",
                "--wetness", str(cfg["wetness"]), "--translucency", str(cfg["translucency"]),
                "--cov_scale", str(cfg["gsplat_cov_scale"]), "--opacity", str(cfg["gsplat_opacity"]),
            ], env=gs_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
            if cfg.get("family") == "F07":
                import shutil
                for vn in ("overcast.png", "macro.png", "porch_2700k.png", "headlight_grazing.png", "sunbreak_backlight.png"):
                    if (gs_out / vn).exists():
                        shutil.copy2(str(gs_out / vn), str(hdir / vn))
            (hdir / "gspl_source.npz").unlink(missing_ok=True)

        # Build crisp 1920px hero presentation plate: REAL WILD PHOTO | Hero Overcast | 1:1 Macro | Relit
        if ok:
            ref_p = ROOT / item["real_reference_photo"]
            tw, th, pad, hdr = 620, 420, 14, 34
            top_bar = 54
            panels = [
                ("REAL WILD PHOTO (UK/Scotland)", ref_p),
                ("HERO RENDER: Overcast (1440px / 128 spp)", hdir / "overcast.png"),
                ("HERO RENDER: 1:1 Botanical Macro", hdir / "macro.png"),
                ("HERO RENDER: Sunbreak / 2700K Relit", hdir / ("sunbreak_backlight.png" if (hdir / "sunbreak_backlight.png").exists() else "porch_2700k.png")),
            ]
            canvas = Image.new("RGB", (2 * tw + 3 * pad, top_bar + 2 * (th + hdr) + 3 * pad), (12, 15, 14))
            dr = ImageDraw.Draw(canvas)
            dr.rectangle((0, 0, canvas.width, top_bar), fill=(18, 24, 20))
            dr.text((16, 10), f"TOP-20 OPTION #{rank:02d} — {eid} [{item['family']}] · {item['name']}", fill=(242, 248, 244))
            m = item["metrics"]
            dr.text((16, 30), f"Score: {item['composite_score']}/100 | RealPhotoCos: {m['real_photo_perceptual_cos']} | FFT Micro: {m['fft_microdetail_score']} | LabGamut: {m['lab_gamut_match']} | {item['tri_count']:,} tris ({item['method']})", fill=(140, 238, 165))
            for idx, (lbl, p) in enumerate(panels):
                r, c = divmod(idx, 2)
                x0 = pad + c * (tw + pad)
                y0 = top_bar + pad + r * (th + hdr + pad)
                if p.exists():
                    canvas.paste(ImageOps.fit(Image.open(p).convert("RGB"), (tw, th), Image.Resampling.LANCZOS), (x0, y0))
                dr.rectangle((x0, y0 + th, x0 + tw, y0 + th + hdr), fill=(22, 44, 28) if idx == 0 else (22, 26, 28))
                dr.text((x0 + 10, y0 + th + 9), lbl, fill=(145, 248, 168) if idx == 0 else (232, 238, 242))
            canvas.save(out_root / f"OPTION_{rank:02d}_{eid}_vs_real.jpg", "JPEG", quality=93)

        dt = round(time.time() - t0, 1)
        with lock:
            results.append({"rank": rank, "id": eid, "ok": ok, "sec": dt})
            print(f"[HERO GPU {gpu_id}] #{rank:02d} {eid}: {'OK' if ok else 'FAIL'} in {dt}s", flush=True)
        q.task_done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top20", default=str(CAT_DIR / "experiments_108/top20_ranked.json"))
    ap.add_argument("--out", default=str(CAT_DIR / "top20_hero_renders"))
    ap.add_argument("--gpus", default="0,1,2,3,4")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    top20 = json.loads(Path(args.top20).read_text())["top20"]
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]

    q = queue.Queue()
    for it in top20:
        q.put(it)
    results = []
    lock = threading.Lock()
    threads = [threading.Thread(target=worker, args=(gid, q, out_root, results, lock)) for gid in gpu_ids]
    for th in threads: th.start()
    for th in threads: th.join()
    print(f"=== TOP-20 HERO RENDERS COMPLETE: {sum(1 for r in results if r['ok'])}/{len(results)} OK ===")


if __name__ == "__main__":
    main()
