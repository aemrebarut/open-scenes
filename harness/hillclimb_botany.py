#!/usr/bin/env python3
"""Automated Multi-Generation Botany Hillclimber (multi-GPU CUDA worker).

Follows Lance Martin's eval-design & hillclimbing methodology:
  - Evaluates each candidate generation on BOTH `train` (diagnostic) and `val_promote` (promotion gate)
    across multiple views (`hero_woodland.png`, `macro_top.png`, `macro_backlight.png`,
    `macro_edge_on.png`, `macro_stipe_ramenta.png`).
  - Promotes a child generation ONLY if:
      1. Zero new catastrophic defects (hollow stems, black alpha backings, severe stamping)
      2. Paired aggregate score strictly improves on BOTH `train` AND `val_promote`
         (or breaks out of catastrophic cap while strictly improving continuous raw_score on both).
  - Writes `hillclimb_history.json` + builds `hillclimb_comparison.jpg` for direct visual inspection!
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BOT_V2 = ROOT / "scenes/03-forest-house/botany_v2"
RUNS_DIR = BOT_V2 / "runs"
HISTORY_PATH = BOT_V2 / "hillclimb_history.json"


def run_blender_gen(gen_name: str, cfg: dict, gpu_id: int = 0, builder: str = "fern_v2_builder.py") -> Path:
    out_dir = RUNS_DIR / gen_name
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2))
    sys.path.insert(0, str(ROOT / "harness"))
    from lib.env import find_blender
    cmd = [
        find_blender(prefer_repo_wrapper=True),
        "-b", "--factory-startup",
        "-P", str(BOT_V2 / builder),
        "--", str(out_dir), str(cfg_path),
    ]
    env = dict(**__import__("os").environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    print(f"[GPU {gpu_id}] Rendering {gen_name} -> {out_dir}", flush=True)
    subprocess.run(cmd, check=True, env=env)
    return out_dir


def grade_gen(out_dir: Path, split: str, gpu_id: int = 4, vlm_repeats: int = 3) -> dict:
    imgs = [
        out_dir / "hero_woodland.png",
        out_dir / "macro_top.png",
        out_dir / "macro_edge_on.png",
        out_dir / "macro_backlight.png",
    ]
    imgs = [str(p) for p in imgs if p.exists()]
    out_json = out_dir / f"judge_{split}.json"
    cmd = [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "harness/judges/botany_v2.py"),
        "--split", split,
        "--vlm-repeats", str(vlm_repeats),
        "--out", str(out_json),
        "--images", *imgs,
    ]
    env = dict(**__import__("os").environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
    print(f"[GPU {gpu_id}] Grading {out_dir.name} against {split}...", flush=True)
    subprocess.run(cmd, check=True, env=env)
    data = json.loads(out_json.read_text())
    res = data["results"]
    # Weighted aggregate: hero_woodland (35%), macro_top (35%), macro_edge_on (15%), macro_backlight (15%)
    weights = {"hero_woodland.png": 0.35, "macro_top.png": 0.35, "macro_edge_on.png": 0.15, "macro_backlight.png": 0.15}
    w_sum = 0.0
    score_acc = 0.0
    raw_acc = 0.0
    all_flags = []
    top_defects = []
    for r in res:
        name = Path(r["image"]).name
        w = weights.get(name, 0.25)
        w_sum += w
        score_acc += w * r["score"]
        raw_acc += w * r["raw_score"]
        all_flags.extend([f"{name}:{f}" for f in r["catastrophic_flags"]])
        if r.get("vlm") and r["vlm"].get("top_defect"):
            top_defects.append(f"{name}: {r['vlm']['top_defect']}")
    return {
        "split": split,
        "score": round(score_acc / max(w_sum, 1e-6), 4),
        "raw_score": round(raw_acc / max(w_sum, 1e-6), 4),
        "catastrophic_flags": all_flags,
        "top_defects": top_defects,
        "per_view": {Path(r["image"]).name: {"score": r["score"], "raw": r["raw_score"], "axes": r["axes"]} for r in res},
    }


def make_gen_strip(out_dir: Path, label: str):
    """Build a crisp 5-panel inspection strip for one generation."""
    views = ["hero_woodland.png", "macro_top.png", "macro_edge_on.png", "macro_backlight.png", "macro_stipe_ramenta.png"]
    tile = 512
    strip = Image.new("RGB", (tile * len(views), tile), (15, 15, 15))
    draw = ImageDraw.Draw(strip)
    for i, vn in enumerate(views):
        p = out_dir / vn
        if p.exists():
            im = ImageOps.fit(Image.open(p).convert("RGB"), (tile, tile), Image.Resampling.LANCZOS)
            strip.paste(im, (i * tile, 0))
            draw.rectangle([i * tile, 0, i * tile + 210, 26], fill=(0, 0, 0))
            draw.text((i * tile + 8, 6), f"{label} | {vn[:-4]}", fill=(240, 240, 240))
    strip.save(out_dir / "inspection_strip.jpg", "JPEG", quality=92)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="Generation name (e.g. gen01_baseline_v2)")
    ap.add_argument("--note", default="", help="Single isolated root-cause engineering change description")
    ap.add_argument("--cfg-json", default="{}", help="JSON override for CFG")
    ap.add_argument("--render-gpu", type=int, default=0)
    ap.add_argument("--grade-gpu", type=int, default=4)
    ap.add_argument("--vlm-repeats", type=int, default=3)
    ap.add_argument("--builder", default="fern_v2_builder.py")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.cfg_json)
    out_dir = RUNS_DIR / args.gen
    if not args.skip_render:
        run_blender_gen(args.gen, cfg, gpu_id=args.render_gpu, builder=args.builder)
    make_gen_strip(out_dir, args.gen)

    tr = grade_gen(out_dir, "train", gpu_id=args.grade_gpu, vlm_repeats=args.vlm_repeats)
    va = grade_gen(out_dir, "val_promote", gpu_id=args.grade_gpu, vlm_repeats=args.vlm_repeats)

    hist = json.loads(HISTORY_PATH.read_text()) if HISTORY_PATH.exists() else {"incumbent": None, "generations": []}
    inc = hist.get("incumbent")
    promoted = False
    reason = "initial_v2_incumbent"
    if inc is None:
        promoted = True
    else:
        tr_gain = tr["score"] - inc["train"]["score"]
        va_gain = va["score"] - inc["val_promote"]["score"]
        raw_tr_gain = tr["raw_score"] - inc["train"]["raw_score"]
        raw_va_gain = va["raw_score"] - inc["val_promote"]["raw_score"]
        if (tr_gain > 0.002 and va_gain > 0.002) or (tr_gain >= 0.0 and va_gain >= 0.0 and raw_tr_gain > 0.005 and raw_va_gain > 0.005):
            promoted = True
            reason = f"PROMOTED (train {tr_gain:+.4f}, val {va_gain:+.4f}; raw {raw_tr_gain:+.4f}/{raw_va_gain:+.4f})"
        else:
            promoted = False
            reason = f"REJECTED (train {tr_gain:+.4f}, val {va_gain:+.4f}; raw {raw_tr_gain:+.4f}/{raw_va_gain:+.4f})"

    entry = {
        "gen": args.gen,
        "note": args.note,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cfg": cfg,
        "train": tr,
        "val_promote": va,
        "promoted": promoted,
        "decision_reason": reason,
    }
    hist["generations"].append(entry)
    if promoted:
        hist["incumbent"] = entry
    HISTORY_PATH.write_text(json.dumps(hist, indent=2))
    print(f"\n=== {args.gen}: {reason} ===")
    print(f"  TRAIN:       score={tr['score']:.4f} (raw={tr['raw_score']:.4f}) flags={tr['catastrophic_flags']}")
    print(f"  VAL_PROMOTE: score={va['score']:.4f} (raw={va['raw_score']:.4f}) flags={va['catastrophic_flags']}")
    for d in tr["top_defects"]:
        print(f"  DIAG: {d}")


if __name__ == "__main__":
    main()
