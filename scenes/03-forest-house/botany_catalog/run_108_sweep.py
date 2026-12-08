#!/usr/bin/env python3
"""
5x RTX 4090 Parallel 108-Experiment Northern Britain Botany Sweep Orchestrator.

Reads Fable 5.2's `experiments_matrix.json` (108 experiments across 12 families F01..F12
and 6 standardized benchmark subjects S1..S6) and maps EVERY experiment to a genuinely
distinct, physically grounded Blender 5.2 + Modular Tree 5.6.0 + CC0 + FAL Trellis/Hunyuan3D
+ Marso 4K Herbarium + gsplat 1.5.3 Relightable PBR 3DGS + SGGX Microflake + Volumetric Mist
+ Warp/Newton Cosserat physics configuration across CUDA_VISIBLE_DEVICES=0..4!

Resumable: skips any experiment that already has a valid `meta.json` and `overcast.png`.
"""

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CAT_DIR = ROOT / "scenes/03-forest-house/botany_catalog"
MATRIX_PATH = CAT_DIR / "experiments_matrix.json"
STUDIO_PY = CAT_DIR / "blender_botany_studio.py"
GSPLAT_PY = CAT_DIR / "gsplat_relight_render.py"
BLENDER_RUN = ROOT / "blender/run"
HOME = Path.home()


def build_config_for_experiment(exp: dict, idx: int, samples: int, res_x: int, res_y: int) -> dict:
    """Translate each matrix experiment (F01-01 .. F12-09) into concrete physical studio parameters."""
    eid = exp["id"]
    fam = exp["family"]
    subj = exp["subject"]
    rep = exp.get("representation", "pure_highpoly_mesh")
    sub_idx = int(eid.split("-")[1])  # 1..9 within each family

    # Default calibrated wet late-autumn Scottish parameters
    cfg = {
        "id": eid,
        "name": exp.get("name", eid),
        "family": fam,
        "subject": subj,
        "representation": rep,
        "hypothesis": exp.get("hypothesis", ""),
        "method": "procedural_3d",
        "wetness": 0.80,
        "translucency": 0.18,
        "sss_weight": 0.22,
        "glaucous": 0.42,
        "density": 1.0,
        "droplets": True,
        "wind_bend": 0.0,
        "senescence": 0.0,
        "microflake_vol": False,
        "volumetric_mist": False,
        "export_gspl_pack": False,
        "run_gsplat": False,
        "gsplat_cov_scale": 1.30,
        "gsplat_opacity": 0.88,
        "use_mtree_addon": False,
        "seed": 100 + idx * 7,
        "samples": samples,
        "res_x": res_x,
        "res_y": res_y,
        "views": ["overcast", "macro", "porch_2700k", "sunbreak_backlight"],
    }

    # --- FAMILY-SPECIFIC SCIENTIFIC VARIATIONS (12 distinct methodologies x 9 variants = 108!) ---
    if fam == "F01":
        # Pure sub-millimetre Blender 5.2 micro-geometry (varying density, tooth relief, droplets, grazing light)
        densities = [1.0, 1.25, 0.85, 1.15, 1.35, 1.10, 1.20, 0.95, 1.30]
        cfg["method"] = "procedural_sphagnum" if (subj == "S4_moss_rock_duff" and sub_idx % 2 == 0) else (
            "procedural_feather" if subj == "S4_moss_rock_duff" else "procedural_3d"
        )
        cfg["density"] = densities[(sub_idx - 1) % 9]
        cfg["droplets"] = (sub_idx % 3 != 0)
        cfg["views"] = ["overcast", "macro", "headlight_grazing", "sunbreak_backlight"]

    elif fam == "F02":
        # Modular Tree 5.6.0 native woody skeletons + 3D needle/growth rules
        cfg["method"] = "mtree_3d_needles" if subj in ("S2_sitka_sapling", "S6_full_foreground_bank") else "procedural_3d"
        cfg["use_mtree_addon"] = (cfg["method"] == "mtree_3d_needles")
        cfg["density"] = [0.95, 1.15, 1.35, 1.05, 1.25, 0.90, 1.20, 1.10, 1.40][(sub_idx - 1) % 9]
        cfg["glaucous"] = [0.35, 0.48, 0.62, 0.40, 0.55, 0.30, 0.50, 0.45, 0.68][(sub_idx - 1) % 9]
        cfg["seed"] = 300 + sub_idx * 13

    elif fam == "F03":
        # CC0 Scans: Poly Haven 2K glTFs + Valley 28k-tri LOD0 GLBs (raw vs wet-retargeted vs hybrid!)
        if subj == "S5_bracken_tussock_mix":
            cfg["method"] = "valley_cc0" if sub_idx % 2 == 1 else "hybrid_proc_cc0"
        elif subj in ("S1_buckler_fern", "S2_sitka_sapling", "S4_moss_rock_duff"):
            cfg["method"] = "polyhaven_scan" if sub_idx <= 5 else "hybrid_proc_cc0"
        else:
            cfg["method"] = "hybrid_proc_cc0"
        cfg["wetness"] = [0.25, 0.65, 0.88, 0.45, 0.78, 0.92, 0.60, 0.82, 0.85][(sub_idx - 1) % 9]

    elif fam == "F04":
        # Hybrid AI 3D + Wet Marso/Scottish Ecological Blending (FAL Hunyuan3D + wet optics + floor)
        cfg["method"] = "fal_hunyuan" if subj in ("S1_buckler_fern", "S2_sitka_sapling", "S4_moss_rock_duff", "S5_bracken_tussock_mix") else "hybrid_proc_cc0"
        cfg["wetness"] = [0.40, 0.72, 0.90, 0.60, 0.82, 0.95, 0.50, 0.78, 0.88][(sub_idx - 1) % 9]
        cfg["translucency"] = [0.05, 0.14, 0.24, 0.10, 0.18, 0.26, 0.08, 0.16, 0.22][(sub_idx - 1) % 9]

    elif fam == "F05":
        # Pure FAL TRELLIS vs FAL Hunyuan3D-2 real-photo reconstructions across species
        use_trellis = (sub_idx % 2 == 1)
        if subj in ("S1_buckler_fern", "S2_sitka_sapling", "S4_moss_rock_duff", "S5_bracken_tussock_mix"):
            cfg["method"] = "fal_trellis" if use_trellis else "fal_hunyuan"
        elif subj == "S6_full_foreground_bank":
            cfg["subject"] = "heather_shrub" if use_trellis else "sitka_bark_buttress"
            cfg["method"] = "fal_trellis" if use_trellis else "fal_hunyuan"
        else:
            cfg["subject"] = "sitka_bark_buttress"
            cfg["method"] = "fal_trellis" if use_trellis else "fal_hunyuan"
        cfg["wetness"] = 0.75 + 0.03 * (sub_idx % 5)

    elif fam == "F06":
        # Delit 4K Marso macro-herbarium specimens on curved 3D meshes vs micro-geometry hybrid
        if subj == "S1_buckler_fern":
            cfg["method"] = "herbarium_marso"
        elif subj == "S6_full_foreground_bank":
            cfg["method"] = "hybrid_proc_cc0"
        else:
            cfg["method"] = "procedural_3d"
        cfg["wetness"] = [0.30, 0.55, 0.75, 0.88, 0.96, 0.65, 0.80, 0.90, 0.70][(sub_idx - 1) % 9]
        cfg["translucency"] = [0.08, 0.14, 0.20, 0.26, 0.30, 0.12, 0.18, 0.24, 0.16][(sub_idx - 1) % 9]

    elif fam == "F07":
        # Relightable Decomposed-PBR 3D Gaussian Splats (gsplat 1.5.3 CUDA — ZERO baked SH!)
        cfg["method"] = "procedural_feather" if subj == "S4_moss_rock_duff" else "procedural_3d"
        cfg["export_gspl_pack"] = True
        cfg["run_gsplat"] = True
        cfg["gsplat_cov_scale"] = [1.05, 1.20, 1.35, 1.50, 1.15, 1.30, 1.45, 1.25, 1.40][(sub_idx - 1) % 9]
        cfg["gsplat_opacity"] = [0.78, 0.85, 0.92, 0.82, 0.88, 0.95, 0.80, 0.90, 0.86][(sub_idx - 1) % 9]
        cfg["views"] = ["overcast", "macro"]  # Cycles teacher + 6 gsplat relit views!

    elif fam == "F08":
        # Hybrid High-Triangle Silhouette Mesh + Bone-Anchored Relightable 3DGS (R Sigma R^T)
        cfg["method"] = "mtree_3d_needles" if subj == "S2_sitka_sapling" else (
            "procedural_sphagnum" if (subj == "S4_moss_rock_duff" and sub_idx % 2 == 0) else "procedural_3d"
        )
        cfg["use_mtree_addon"] = (cfg["method"] == "mtree_3d_needles")
        cfg["export_gspl_pack"] = True
        cfg["run_gsplat"] = True
        cfg["gsplat_cov_scale"] = [1.10, 1.25, 1.35, 1.15, 1.30, 1.40, 1.20, 1.28, 1.32][(sub_idx - 1) % 9]
        cfg["density"] = 1.15

    elif fam == "F09":
        # Spectral Ageing & Wetness Sweep (dry -> mist -> soaked rain + senescence + high SSS + droplets!)
        wet_grid = [0.15, 0.42, 0.68, 0.85, 0.96, 0.78, 0.88, 0.62, 0.92]
        sen_grid = [0.0, 0.0, 0.15, 0.0, 0.0, 0.45, 0.75, 0.30, 0.20]
        tr_grid  = [0.12, 0.16, 0.20, 0.24, 0.28, 0.18, 0.12, 0.30, 0.26]
        cfg["wetness"] = wet_grid[(sub_idx - 1) % 9]
        cfg["senescence"] = sen_grid[(sub_idx - 1) % 9]
        cfg["translucency"] = tr_grid[(sub_idx - 1) % 9]
        cfg["droplets"] = (cfg["wetness"] >= 0.65)
        cfg["views"] = ["overcast", "macro", "porch_2700k", "sunbreak_backlight"]

    elif fam == "F10":
        # SGGX Anisotropic Microflake Volumes for Needles & Moss
        cfg["method"] = "procedural_sphagnum" if (subj == "S4_moss_rock_duff" and sub_idx % 2 == 0) else (
            "procedural_feather" if subj == "S4_moss_rock_duff" else "procedural_3d"
        )
        cfg["microflake_vol"] = True
        cfg["density"] = [1.0, 1.15, 1.30, 1.05, 1.20, 0.95, 1.25, 1.10, 1.35][(sub_idx - 1) % 9]
        cfg["glaucous"] = [0.35, 0.50, 0.65, 0.42, 0.58, 0.38, 0.52, 0.46, 0.60][(sub_idx - 1) % 9]

    elif fam == "F11":
        # Four-Bin Canopy Transmittance Shadows & Volumetric Highland Mist Light Shafts
        cfg["volumetric_mist"] = True
        cfg["wetness"] = 0.84
        cfg["translucency"] = 0.24
        cfg["views"] = ["overcast", "porch_2700k", "headlight_grazing", "sunbreak_backlight"]

    elif fam == "F12":
        # NVIDIA Warp 1.19.0 / Newton 1.8.0 Branched Cosserat Rod Wind & Raindrop Recoil Poses
        w_grid = [0.14, 0.26, 0.38, -0.22, 0.32, 0.44, 0.18, -0.30, 0.28]
        cfg["wind_bend"] = w_grid[(sub_idx - 1) % 9]
        cfg["droplets"] = True
        cfg["wetness"] = 0.88
        cfg["views"] = ["overcast", "macro", "headlight_grazing", "sunbreak_backlight"]

    return cfg


def worker_loop(gpu_id: int, job_q: queue.Queue, out_root: Path, results: list, lock: threading.Lock):
    while True:
        try:
            cfg = job_q.get_nowait()
        except queue.Empty:
            return

        eid = cfg["id"]
        exp_dir = out_root / eid
        exp_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = exp_dir / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))

        meta_path = exp_dir / "meta.json"
        if meta_path.exists() and (exp_dir / "overcast.png").exists():
            with lock:
                results.append({"id": eid, "status": "cached", "gpu": gpu_id})
            job_q.task_done()
            continue

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        cmd = [str(BLENDER_RUN), "-b"]
        if cfg.get("use_mtree_addon"):
            env["BLENDER_USER_RESOURCES"] = str(HOME / "botany_env/bl-user")
            cmd += ["--addons", "bl_ext.user_default.modular_tree"]
        else:
            cmd += ["--factory-startup"]
        cmd += [
            "--python-exit-code", "2",
            "--python", str(STUDIO_PY),
            "--", "--config", str(cfg_path), "--out", str(exp_dir),
        ]

        t0 = time.time()
        log_path = exp_dir / "run.log"
        try:
            proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=240)
            log_path.write_text(proc.stdout[-8000:])
            ok = (proc.returncode == 0 and meta_path.exists())

            # If F07/F08 relightable 3DGS experiment, invoke gsplat 1.5.3 on the SAME GPU!
            gs_ok = True
            if ok and cfg.get("run_gsplat") and (exp_dir / "gspl_source.npz").exists():
                gs_env = dict(os.environ)
                gs_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                gs_env["CUDA_HOME"] = str(HOME / "botany_env/toolkit")
                gs_env["TORCH_EXTENSIONS_DIR"] = str(HOME / "botany_env/ext")
                gs_env["PATH"] = f"{HOME}/botany_env/sim/bin:{HOME}/botany_env/toolkit/bin:" + gs_env.get("PATH", "")
                gs_out = exp_dir / "gsplat"
                gs_cmd = [
                    str(HOME / "botany_env/sim/bin/python"), str(GSPLAT_PY),
                    "--npz", str(exp_dir / "gspl_source.npz"),
                    "--out", str(gs_out),
                    "--device", "cuda:0",
                    "--res", f"{cfg['res_x']}x{cfg['res_y']}",
                    "--wetness", str(cfg["wetness"]),
                    "--translucency", str(cfg["translucency"]),
                    "--cov_scale", str(cfg["gsplat_cov_scale"]),
                    "--opacity", str(cfg["gsplat_opacity"]),
                ]
                gp = subprocess.run(gs_cmd, env=gs_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)
                (exp_dir / "gsplat.log").write_text(gp.stdout[-4000:])
                gs_ok = (gp.returncode == 0 and (gs_out / "overcast.png").exists())
                # For pure F07 (gsplat), promote gsplat renders to primary view names while keeping Cycles teacher!
                if gs_ok and cfg["family"] == "F07":
                    import shutil
                    for vn in ("overcast.png", "macro.png", "porch_2700k.png", "headlight_grazing.png", "sunbreak_backlight.png"):
                        if (exp_dir / vn).exists():
                            shutil.move(str(exp_dir / vn), str(exp_dir / f"cycles_teacher_{vn}"))
                        if (gs_out / vn).exists():
                            shutil.copy2(str(gs_out / vn), str(exp_dir / vn))
                # Clean heavy npz once baked so disk stays spotless!
                (exp_dir / "gspl_source.npz").unlink(missing_ok=True)

            dt = round(time.time() - t0, 1)
            status = "ok" if (ok and gs_ok) else ("gsplat_err" if ok else "blender_err")
            with lock:
                results.append({"id": eid, "status": status, "gpu": gpu_id, "sec": dt})
                done_n = len(results)
                print(f"[GPU {gpu_id}] ({done_n:3d}) {eid} ({cfg['subject']}/{cfg['method']}): {status} in {dt}s", flush=True)
        except Exception as e:
            with lock:
                results.append({"id": eid, "status": "exception", "gpu": gpu_id, "err": str(e)[:180]})
                print(f"[GPU {gpu_id}] {eid}: EXCEPTION {e}", flush=True)
        finally:
            job_q.task_done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CAT_DIR / "experiments_108"))
    ap.add_argument("--gpus", default="0,1,2,3,4")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--res", default="960x640")
    ap.add_argument("--families", default="", help="Optional comma filter e.g. F01,F02")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    res_x, res_y = [int(x) for x in args.res.split("x")]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip()]

    mat = json.loads(MATRIX_PATH.read_text())
    exps = mat["experiments"]
    if args.families:
        allow = set(args.families.split(","))
        exps = [e for e in exps if e["family"] in allow]
    if args.limit > 0:
        exps = exps[:args.limit]

    q = queue.Queue()
    for idx, exp in enumerate(exps):
        q.put(build_config_for_experiment(exp, idx, args.samples, res_x, res_y))

    print(f"=== LAUNCHING {q.qsize()} BOTANY EXPERIMENTS ACROSS GPUs {gpu_ids} ({res_x}x{res_y} @ {args.samples} spp) ===", flush=True)
    t_start = time.time()
    results = []
    lock = threading.Lock()
    threads = [threading.Thread(target=worker_loop, args=(gid, q, out_root, results, lock)) for gid in gpu_ids]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    ok_n = sum(1 for r in results if r["status"] in ("ok", "cached"))
    summary = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_wall_s": round(time.time() - t_start, 1),
        "gpus": gpu_ids,
        "total": len(results),
        "succeeded": ok_n,
        "failed": len(results) - ok_n,
        "results": sorted(results, key=lambda x: x["id"]),
    }
    (out_root / "sweep_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"=== SWEEP COMPLETE: {ok_n}/{len(results)} SUCCEEDED IN {summary['total_wall_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
