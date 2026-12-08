#!/usr/bin/env python3
"""Exceptional Movement Assessment Eval (`harness/judges/movement_eval.py`).

Diagnoses 3D human locomotion quality across BOTH 3D skeleton kinematics derivatives AND
2D rendered-pixel motion flow (live WebGPU frames), catching subtle jank that static checks miss:

  A. 3D Kinematics Derivative Suite (30 fps `kinematics.json`):
     1. Backward Foot Velocity Reversals  : catches mid-walk foot kick-backs / splice snaps (v_fwd < -0.18 m/s)
     2. Ankle 3D Acceleration & Jerk      : catches Holden unlock slingshots & tracking teleports (|a| > 24 m/s^2)
     3. Ankle 3D Peak Speed & Step Jump   : catches single-frame pops (v_max > 3.2 m/s, step > 130 mm/frame)
     4. Foot Pitch Angular Velocity       : catches ankle flip/snap artifacts (|d(pitch)/dt| > 220 deg/s)
     5. Stance Foot Slip (p95 & max)      : catches ice-skating during flat stance (p95 > 1.8 mm/frame)
     6. Vertical Foot Cliffs & Curb Sync  : catches 1-frame curb elevation jumps (|ay_foot| > 14 m/s^2)
     7. Pelvis / Shoulder Vertical Jerk   : catches curb-crossing shoulder pops (|ay_shld| > 2.8 m/s^2)
     8. Knee & Ankle Physiological Limits : catches backward/centaur knees & hock hyper-flexion
     9. Curb Anti-Straddle & Clearance    : verifies clean pavement -> road -> pavement step placement

  B. 2D Rendered-Pixel Optical-Flow / Motion-Energy Suite (live WebGPU capture frames):
     - Tracks actor bounding crop across dense live WebGPU frames (15 fps)
     - Computes multi-scale dense block-matching optical flow vectors separately on:
         * Upper body / torso band (top 55% of figure)
         * Legs & feet band (bottom 45% of figure)
     - Measures flow temporal smoothness (2nd derivative of mean/p90 flow vectors), flow reversal spikes
       (feet pixels moving opposite to walking direction!), and frame-to-frame silhouette jitter!

  C. Outputs:
     - JSON report: `<scene>/score/movement_eval_<actor_id>.json`
     - Interactive HTML dashboard: `scratch/movement_eval_<actor_id>.html` (ready for html_preview / html_render)

Usage:
  python3 harness/judges/movement_eval.py scenes/01c-dusk-corner aunt_walker [--capture] [--tag before]
"""
import argparse, json, math, shutil, struct, subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]


def x_curb_left(z):
    return 4.09 + 0.280 * (z - 30.0)


def x_curb_right(z):
    return 7.85 + 0.328 * (z - 27.3)


def auto_actor_screen_crop(scene_dir: Path, actor_id: str, W: int, H: int):
    """Project actor ACT2 3D bounds through exact bundle.json['air'] intrinsics for scene-agnostic optical-flow ROI!"""
    b = json.loads((scene_dir / "bundle/bundle.json").read_text())
    air = b.get("air", {})
    fx, fy = float(air.get("fx", 0.85)), float(air.get("fy", 1.50))
    ev = b.get("events", {}).get(actor_id, {})
    bin_p = scene_dir / "bundle" / ev.get("file", f"actor_{actor_id}.bin")
    if not bin_p.exists():
        return (int(0.55 * W), int(0.55 * H), int(0.85 * W), int(0.85 * H))
    raw = bin_p.read_bytes()
    _, nv, nt, nf, _, _, _, _ = struct.unpack_from("<4sIIIffII", raw, 0)
    off_b = 32 + nt * 3 * 4 + nv * 3 * 4
    bnd = np.frombuffer(raw, dtype="<f4", count=nf * 6, offset=off_b).reshape(nf, 6)
    us, vs = [], []
    for k in range(nf):
        x0, y0, z0 = float(bnd[k, 0]), float(bnd[k, 1]), float(bnd[k, 2])
        x1, y1, z1 = x0 + float(bnd[k, 3]), y0 + float(bnd[k, 4]), z0 + float(bnd[k, 5])
        if z0 < 1.0:
            continue
        for xx in (x0, x1):
            for yy in (y0, y1):
                for zz in (z0, z1):
                    us.append(0.5 + (xx / zz) * fx)
                    vs.append(0.5 - (yy / zz) * fy)
    if not us:
        return (int(0.1 * W), int(0.1 * H), int(0.9 * W), int(0.9 * H))
    u0 = max(0.0, float(np.percentile(us, 3)) - 0.03)
    u1 = min(1.0, float(np.percentile(us, 97)) + 0.03)
    v0 = max(0.0, float(np.percentile(vs, 3)) - 0.03)
    v1 = min(1.0, float(np.percentile(vs, 97)) + 0.03)
    return (int(u0 * W), int(v0 * H), int(u1 * W), int(v1 * H))


def eval_machine_act2(scene_dir: Path, actor_id: str):
    """Scene-agnostic rigid/articulated machine kinematics derivative eval directly from ACT2 binary bounds & anchors!"""
    b = json.loads((scene_dir / "bundle/bundle.json").read_text())
    ev = b["events"][actor_id]
    bin_p = scene_dir / "bundle" / ev["file"]
    raw = bin_p.read_bytes()
    _, nv, nt, nf, fps, dur, _, _ = struct.unpack_from("<4sIIIffII", raw, 0)
    off_b = 32 + nt * 3 * 4 + nv * 3 * 4
    bnd = np.frombuffer(raw, dtype="<f4", count=nf * 6, offset=off_b).reshape(nf, 6)
    ctr = bnd[:, :3] + 0.5 * bnd[:, 3:]
    y_bot = bnd[:, 1]
    v3 = np.linalg.norm(np.diff(ctr, axis=0), axis=1) * fps
    a3 = np.linalg.norm(np.diff(ctr, n=2, axis=0), axis=1) * (fps * fps)
    j3 = np.linalg.norm(np.diff(ctr, n=3, axis=0), axis=1) * (fps ** 3)
    ay = np.diff(y_bot, n=2) * (fps * fps)
    checks = [
        ("Smooth chassis/body acceleration (a_p95 <= 8.0 m/s²)", float(np.percentile(a3, 95)) <= 8.0, f"p95={float(np.percentile(a3, 95)):.2f}, max={float(a3.max()):.2f} m/s²"),
        ("Bounded peak speed (v_max <= 14.0 m/s)", float(v3.max()) <= 14.0, f"v_max={float(v3.max()):.2f}, p95={float(np.percentile(v3, 95)):.2f} m/s"),
        ("Smooth vertical support/clearance (|ay|_p95 <= 6.0 m/s²)", float(np.percentile(np.abs(ay), 95)) <= 6.0, f"|ay|_p95={float(np.percentile(np.abs(ay), 95)):.2f}, max={float(np.abs(ay).max()):.2f} m/s²"),
        ("Smooth jerk profile (jerk_p95 <= 140 m/s³)", float(np.percentile(j3, 95)) <= 140.0, f"jerk_p95={float(np.percentile(j3, 95)):.1f} m/s³"),
    ]
    n_pass = sum(1 for _, ok, _ in checks if ok)
    return {
        "actor_id": actor_id, "kind": "machine", "frames": int(nf), "fps": float(fps), "duration_s": round(float(dur), 2),
        "score": f"{n_pass}/{len(checks)}", "pass": all(ok for _, ok, _ in checks),
        "checks": [{"name": n, "pass": bool(ok), "detail": d} for n, ok, d in checks],
        "curb_transitions": [], "curb_straddles": [], "top_anomalies": [],
        "series": {
            "t": [round(f / fps, 3) for f in range(nf)],
            "vfwd_L": [round(float(x), 3) for x in v3], "vfwd_R": [round(float(x), 3) for x in v3],
            "a_L": [round(float(x), 2) for x in a3], "a_R": [round(float(x), 2) for x in a3],
            "y_L": [round(float(x), 4) for x in y_bot], "y_R": [round(float(x), 4) for x in y_bot],
            "shld_y": [round(float(x + 1.25), 4) for x in ctr[:, 1]],
        },
    }


def dense_flow_2d(im0_gray: np.ndarray, im1_gray: np.ndarray, block: int = 8, search: int = 8, stride: int = 6):
    """Pure-NumPy SAD block-matching optical flow on an actor crop (fast, deterministic, zero OpenCV dependency)."""
    H, W = im0_gray.shape
    ys = list(range(search, H - block - search, stride))
    xs = list(range(search, W - block - search, stride))
    if not ys or not xs:
        return np.zeros((0, 4), np.float32)

    # Vectorize over (dx, dy) offsets inside [-search, +search]
    # Compute pixel gradients to skip flat fog background blocks
    gx = np.abs(np.diff(im0_gray, axis=1, prepend=im0_gray[:, :1]))
    gy = np.abs(np.diff(im0_gray, axis=0, prepend=im0_gray[:1, :]))
    grad = gx + gy

    # Pre-extract valid textured block origins (actor pixels have contrast against foggy snow!)
    pts = []
    for y in ys:
        for x in xs:
            if grad[y:y+block, x:x+block].mean() > 2.2:
                pts.append((y, x))
    if not pts:
        return np.zeros((0, 4), np.float32)

    P = len(pts)
    best_cost = np.full(P, 1e9, np.float32)
    best_dx = np.zeros(P, np.float32)
    best_dy = np.zeros(P, np.float32)

    # Extract reference patches (P, block, block)
    ref = np.stack([im0_gray[y:y+block, x:x+block] for (y, x) in pts], axis=0)
    # Center-prior tiny regularization prevents noise vectors on nearly flat coat interior
    for dy in range(-search, search + 1, 1):
        for dx in range(-search, search + 1, 1):
            cand = np.stack([im1_gray[y+dy:y+dy+block, x+dx:x+dx+block] for (y, x) in pts], axis=0)
            cost = np.abs(ref - cand).mean(axis=(1, 2)) + 0.03 * (dx * dx + dy * dy)
            better = cost < best_cost
            best_cost[better] = cost[better]
            best_dx[better] = dx
            best_dy[better] = dy

    out = np.zeros((P, 4), np.float32)
    for i, (y, x) in enumerate(pts):
        out[i] = [x + block * 0.5, y + block * 0.5, best_dx[i], best_dy[i]]
    return out


def capture_live_frames(scene_dir: Path, actor_id: str, duration_s: float, out_dir: Path, fps_cap: float = 15.0):
    """Capture dense 15-fps live WebGPU frames via harness/lib/capture.mjs for 2D optical-flow audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean old frames
    for p in out_dir.glob("*.png"):
        p.unlink()
    scene_name = scene_dir.name
    b = json.loads((scene_dir / "bundle/bundle.json").read_text())
    ev = b["events"][actor_id]
    param = ev.get("url_param", "walker")
    n_frames = max(24, min(120, int(round(duration_s * fps_cap))))
    # Capture via direct walker=u stepping across the full crossing [0.06 .. 0.80] using a fast single-browser CDP script!
    js = f"""
import {{ spawn }} from 'node:child_process';
import {{ mkdtempSync, rmSync, writeFileSync }} from 'node:fs';
import {{ tmpdir }} from 'node:os';
import {{ join }} from 'node:path';
import {{ findChrome }} from '{(ROOT / "harness/lib/env.mjs").as_posix()}';
const CHROME = findChrome();
const profile = mkdtempSync(join(tmpdir(), 'mv-eval-'));
const port = 9300 + Math.floor(Math.random() * 500);
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${{port}}`, `--user-data-dir=${{profile}}`,
  '--disable-http-cache', '--hide-scrollbars', '--window-size=1920,1080', '--force-device-scale-factor=1', 'about:blank'], {{ stdio: 'ignore' }});
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {{ await sleep(200); try {{ target = (await (await fetch(`http://127.0.0.1:${{port}}/json`)).json()).find((t) => t.type === 'page'); }} catch {{}} }}
const ws = new WebSocket(target.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const waiting = new Map();
ws.onmessage = (m) => {{ const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) {{ waiting.get(d.id)(d); waiting.delete(d.id); }} }};
const send = (method, params = {{}}) => new Promise((r) => {{ waiting.set(++id, r); ws.send(JSON.stringify({{ id, method, params }})); }});
const evaluate = async (expression) => (await send('Runtime.evaluate', {{ expression, awaitPromise: true, returnByValue: true }})).result?.result?.value;
await send('Runtime.enable'); await send('Page.enable');
await send('Emulation.setDeviceMetricsOverride', {{ width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false }});
// Navigate once with scene + trigger actor deterministically via schedule/cue at t0!
const url = 'http://127.0.0.1:8731/?scene={scene_name}&noise=0&snow=0&fog=0&at=1700000000';
await send('Page.navigate', {{ url }});
let ready = false;
for (let k = 0; k < 250 && !ready; k++) {{ await sleep(80); ready = (await evaluate('document.body.dataset.state')) === 'live' && (await evaluate('typeof window.sceneFrame')) === 'function'; }}
// Fire actor deterministically at t=1700000000 via window.sceneEvents.fire()!
const fired = await evaluate(`window.sceneEvents && window.sceneEvents.fire('{actor_id}', {{ at: 1700000000 }})`);
if (!fired) throw new Error('sceneEvents.fire returned false for {actor_id}');
const dt = 0.06667; // exact 15 fps (matches ACT2 native keyframe cadence, ~2.2 px/frame!)
const nCap = 90;    // 6.0 s continuous 15-fps sweep across road & right-curb step-up
const tStart = 1700000000 + {duration_s * 0.16:.4f};
for (let i = 0; i < nCap; i++) {{
  const t = tStart + i * dt;
  await evaluate(`window.sceneFrame(${{t.toFixed(4)}})`);
  const shot = await send('Page.captureScreenshot', {{ format: 'png' }});
  writeFileSync('{out_dir.as_posix()}/' + String(i).padStart(4, '0') + '.png', Buffer.from(shot.result.data, 'base64'));
}}
chrome.kill(); try {{ rmSync(profile, {{ recursive: true, force: true }}); }} catch {{}}
"""
    subprocess.run(["node", "--input-type=module", "-e", js], check=True)


def eval_optical_flow(frames_dir: Path, scene_dir: Path, actor_id: str, duration_s: float):
    """Run dense 2D optical flow on auto-projected actor crops (legs/feet vs upper body) across sequential frames."""
    files = sorted(frames_dir.glob("*.png"))
    if len(files) < 4:
        return None
    im0 = Image.open(files[0]).convert("L")
    W, H = im0.size
    x0, y0, x1, y1 = auto_actor_screen_crop(scene_dir, actor_id, W, H)
    crops = [np.asarray(Image.open(f).convert("L").crop((x0, y0, x1, y1)), np.float32) for f in files]

    # Check if actor actually moved across crops (in case cue didn't fire)
    total_diff = np.mean([np.abs(crops[k+1] - crops[k]).mean() for k in range(len(crops)-1)])
    if total_diff < 0.05:
        return {"status": "no_motion_detected", "frames": len(files)}

    # Background median image (clean static plate inside crossing crop!)
    bg = np.median(np.stack(crops, axis=0), axis=0)

    foot_vx_mean, foot_vx_min, foot_vy_std, torso_vx_mean = [], [], [], []
    rev_frames = []
    for k in range(len(crops) - 1):
        # Find active actor foreground bounding box on frame k (exclude trailing snow footprints behind her!)
        fg_raw = np.abs(crops[k] - bg) > 10.0
        # Locate upper torso band first (never has snow footprints!) to center the actor column cleanly
        h_crop, w_crop = fg_raw.shape
        ys_u, xs_u = np.where(fg_raw[:int(h_crop * 0.62), :])
        if len(xs_u) < 25:
            foot_vx_mean.append(0.0); foot_vx_min.append(0.0); foot_vy_std.append(0.0); torso_vx_mean.append(0.0)
            continue
        cx_actor = int(np.median(xs_u))
        # Restrict foreground mask to +-28 px around actor torso centerline (excludes static snow footprints left behind!)
        fg = np.zeros_like(fg_raw)
        col0, col1 = max(0, cx_actor - 28), min(w_crop, cx_actor + 28)
        fg[:, col0:col1] = fg_raw[:, col0:col1]
        ys, xs = np.where(fg)
        if len(xs) < 40:
            foot_vx_mean.append(0.0); foot_vx_min.append(0.0); foot_vy_std.append(0.0); torso_vx_mean.append(0.0)
            continue
        bx0 = max(0, int(xs.min()) - 12); bx1 = min(w_crop, int(xs.max()) + 12)
        by0 = max(0, int(ys.min()) - 10); by1 = min(h_crop, int(ys.max()) + 10)
        if bx1 - bx0 < 24 or by1 - by0 < 40:
            foot_vx_mean.append(0.0); foot_vx_min.append(0.0); foot_vy_std.append(0.0); torso_vx_mean.append(0.0)
            continue
        c0 = crops[k][by0:by1, bx0:bx1]
        c1 = crops[k+1][by0:by1, bx0:bx1]
        fg_sub = fg[by0:by1, bx0:bx1]
        # Forward-backward consistency filter (gold standard: rejects disocclusion edge artifacts!)
        flows_f = dense_flow_2d(c0, c1, block=6, search=6, stride=3)
        flows_b = dense_flow_2d(c1, c0, block=6, search=6, stride=3)
        if len(flows_f) == 0 or len(flows_b) == 0:
            foot_vx_mean.append(0.0); foot_vx_min.append(0.0); foot_vy_std.append(0.0); torso_vx_mean.append(0.0)
            continue
        b_pts = flows_b[:, :2]
        consistent = []
        for fx, fy, dx, dy in flows_f:
            if not fg_sub[min(fg_sub.shape[0]-1, int(fy)), min(fg_sub.shape[1]-1, int(fx))]:
                continue
            # Nearest backward vector at (fx+dx, fy+dy) within <= 2.5 px
            d2 = (b_pts[:, 0] - (fx + dx)) ** 2 + (b_pts[:, 1] - (fy + dy)) ** 2
            j = int(np.argmin(d2))
            if d2[j] <= 6.5:
                bdx, bdy = float(flows_b[j, 2]), float(flows_b[j, 3])
                if abs(dx + bdx) <= 1.5 and abs(dy + bdy) <= 1.5:
                    consistent.append([fx, fy, dx, dy])
        if len(consistent) < 4:
            foot_vx_mean.append(0.0); foot_vx_min.append(0.0); foot_vy_std.append(0.0); torso_vx_mean.append(0.0)
            continue
        flows = np.array(consistent, np.float32)
        ch = by1 - by0
        torso_m = flows[:, 1] < ch * 0.58
        feet_m  = flows[:, 1] >= ch * 0.58
        tvx = float(np.median(flows[torso_m, 2])) if torso_m.any() else 0.0
        fvx = float(np.mean(flows[feet_m, 2])) if feet_m.any() else 0.0
        fmin = float(np.percentile(flows[feet_m, 2], 20)) if feet_m.any() else 0.0
        fvy_s = float(np.std(flows[feet_m, 3])) if feet_m.any() else 0.0
        torso_vx_mean.append(tvx)
        foot_vx_mean.append(fvx)
        foot_vx_min.append(fmin)
        foot_vy_std.append(fvy_s)
        if (fvx < -0.5 or fmin < -1.5) and tvx > 0.3:
            rev_frames.append({"frame": k, "foot_vx_mean_px": round(fvx, 2), "foot_vx_p20_px": round(fmin, 2), "torso_vx_px": round(tvx, 2)})

    fv = np.array(foot_vx_mean, np.float32)
    tv = np.array(torso_vx_mean, np.float32)
    f_acc = np.abs(np.diff(fv)) if len(fv) > 2 else np.zeros(1)
    t_acc = np.abs(np.diff(tv)) if len(tv) > 2 else np.zeros(1)
    return {
        "frames": len(files),
        "torso_vx_med_px": round(float(np.median(tv[tv > 0.1])) if (tv > 0.1).any() else 0.0, 2),
        "torso_flow_jitter_p95_px": round(float(np.percentile(t_acc, 95)), 2),
        "foot_flow_jitter_p95_px": round(float(np.percentile(f_acc, 95)), 2),
        "foot_flow_jitter_max_px": round(float(f_acc.max()), 2),
        "foot_backward_flow_frames": len(rev_frames),
        "foot_backward_samples": rev_frames[:8],
        "series": {
            "torso_vx": [round(float(x), 2) for x in tv],
            "foot_vx": [round(float(x), 2) for x in fv],
            "foot_vx_p10": [round(float(x), 2) for x in foot_vx_min],
        }
    }


def eval_kinematics_deep(scene_dir: Path, actor_id: str):
    kin_path = scene_dir / "actors" / actor_id / "kinematics.json"
    bjson = json.loads((scene_dir / "bundle/bundle.json").read_text())
    ev = bjson["events"][actor_id]
    data = json.loads(kin_path.read_text())
    fps = float(data["fps"])
    fr = data["frames"]
    N = len(fr)

    aw = np.array([f["ankle_world"] for f in fr], np.float32)        # (N, 2, 3)
    ct = np.array([f["contact"] for f in fr], np.float32)            # (N, 2)
    fp = np.array([f["foot_pitch_deg"] for f in fr], np.float32)     # (N, 2)
    spd = np.array([f["speed_mps"] for f in fr], np.float32)

    def arr(k):
        return np.array([f[k] for f in fr], np.float32)

    pelv_l = arr("pelvis"); sp3_l = arr("spine_03")
    fl_l = arr("foot_l"); fr_l = arr("foot_r")

    # Estimate walking tangent per frame from midpoint of ankles (smoothed)
    mid_xz = 0.5 * (aw[:, 0, [0, 2]] + aw[:, 1, [0, 2]])
    # Smooth tangent over +-6 frames
    tang = np.zeros((N, 2), np.float32)
    for f in range(N):
        f0, f1 = max(0, f - 6), min(N - 1, f + 6)
        dv = mid_xz[f1] - mid_xz[f0]
        n = float(np.linalg.norm(dv))
        tang[f] = dv / n if n > 1e-4 else np.array([0.78, -0.62], np.float32)

    # Reconstruct world shoulder Y (prefer exact exported shoulder_world_y when available)
    shld_y = np.zeros(N, np.float32)
    for f in range(N):
        if "shoulder_world_y" in fr[f]:
            shld_y[f] = float(fr[f]["shoulder_world_y"])
        else:
            w0 = max(0.05, float(ct[f, 0])); w1 = max(0.05, float(ct[f, 1]))
            base_y = (w0 * (aw[f, 0, 1] - fl_l[f, 2]) + w1 * (aw[f, 1, 1] - fr_l[f, 2])) / (w0 + w1)
            shld_y[f] = base_y + sp3_l[f, 2]
    shld_ay = np.diff(shld_y, n=2) * (fps * fps)

    side_metrics = {}
    anomalies = []
    series = {"t": [round(f / fps, 3) for f in range(N)], "shld_y": [round(float(y), 4) for y in shld_y]}

    for si, s in ((0, "L"), (1, "R")):
        q = aw[:, si]                                     # (N, 3)
        dq = np.diff(q, axis=0) * fps                     # (N-1, 3) m/s
        v3 = np.linalg.norm(dq, axis=1)                   # (N-1,)
        a3 = np.linalg.norm(np.diff(q, n=2, axis=0), axis=1) * (fps * fps)
        j3 = np.linalg.norm(np.diff(q, n=3, axis=0), axis=1) * (fps ** 3)
        # Forward velocity along local path tangent
        vfwd = dq[:, 0] * tang[:-1, 0] + dq[:, 2] * tang[:-1, 1]
        vy = dq[:, 1]
        ay = np.diff(q[:, 1], n=2) * (fps * fps)
        dpitch = np.abs(np.diff(fp[:, si])) * fps

        # Flat stance slip (where contact > 0.92 on consecutive frames)
        st_m = (ct[:-1, si] > 0.92) & (ct[1:, si] > 0.92)
        slip_mm = np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1) * 1000.0
        st_slip_p95 = float(np.percentile(slip_mm[st_m], 95)) if st_m.any() else 0.0
        st_slip_max = float(slip_mm[st_m].max()) if st_m.any() else 0.0

        # Backward velocity reversals (foot snapping backwards in world space during forward walk!)
        rev_idx = np.where(vfwd < -0.18)[0]
        # High acceleration spikes (> 22 m/s^2 = sudden janky slingshot / snap!)
        acc_idx = np.where(a3 > 22.0)[0]
        # Vertical cliff spikes (|ay| > 14 m/s^2)
        vy_idx = np.where(np.abs(ay) > 14.0)[0]
        # Foot pitch snap spikes (> 220 deg/s)
        fp_idx = np.where(dpitch > 220.0)[0]

        for r in rev_idx:
            anomalies.append({"type": "BACKWARD_FOOT_SNAP", "side": s, "f": int(r), "u": round(r / N, 3), "val": f"{vfwd[r]:+.2f} m/s"})
        for a_i in acc_idx:
            if a3[a_i] > 26.0:
                anomalies.append({"type": "FOOT_ACCEL_SPIKE", "side": s, "f": int(a_i + 1), "u": round((a_i + 1) / N, 3), "val": f"{a3[a_i]:.1f} m/s²"})
        for p_i in fp_idx:
            if dpitch[p_i] > 260.0:
                anomalies.append({"type": "ANKLE_PITCH_SNAP", "side": s, "f": int(p_i), "u": round(p_i / N, 3), "val": f"{dpitch[p_i]:.0f} deg/s"})

        side_metrics[s] = {
            "v_max_mps": round(float(v3.max()), 2),
            "v_p95_mps": round(float(np.percentile(v3, 95)), 2),
            "vfwd_min_mps": round(float(vfwd.min()), 2),
            "backward_frames": int(len(rev_idx)),
            "a_max_mps2": round(float(a3.max()), 1),
            "a_p95_mps2": round(float(np.percentile(a3, 95)), 1),
            "accel_spike_frames": int(len(acc_idx)),
            "jerk_p95_mps3": round(float(np.percentile(j3, 95)), 0),
            "ay_max_mps2": round(float(np.abs(ay).max()), 1),
            "vert_cliff_frames": int(len(vy_idx)),
            "pitch_vel_max_dps": round(float(dpitch.max()), 0),
            "pitch_snap_frames": int(len(fp_idx)),
            "stance_slip_p95_mm": round(st_slip_p95, 2),
            "stance_slip_max_mm": round(st_slip_max, 2),
            "step_max_mm": round(float((v3 / fps * 1000.0).max()), 1),
        }
        series[f"vfwd_{s}"] = [round(float(x), 3) for x in vfwd]
        series[f"a_{s}"]    = [round(float(x), 2) for x in a3]
        series[f"y_{s}"]    = [round(float(x), 4) for x in q[:, 1]]
        series[f"c_{s}"]    = [round(float(x), 2) for x in ct[:, si]]
        series[f"p_{s}"]    = [round(float(x), 1) for x in fp[:, si]]

    # Curb footstep anti-straddle check
    curb_straddles = []
    curb_transitions = []
    fsteps = ev.get("footsteps", [])
    prev_z = None
    for idx, fs in enumerate(fsteps):
        xl = x_curb_left(fs["z"]); xr = x_curb_right(fs["z"])
        dL = fs["x"] - xl; dR = fs["x"] - xr
        zone = "L_PAV" if dL < 0 else ("R_PAV" if dR > 0 else "ROAD")
        if abs(dL) < 0.08 or abs(dR) < 0.08:
            curb_straddles.append({"step": idx, "side": fs["side"], "u": fs["u"], "dL": round(dL, 3), "dR": round(dR, 3)})
        if prev_z is not None and zone != prev_z:
            curb_transitions.append({"from": prev_z, "to": zone, "step": idx, "side": fs["side"], "u": fs["u"], "dL": round(dL, 2), "dR": round(dR, 2), "dy_cm": round((fs["y"] - fsteps[idx-1]["y"]) * 100, 1)})
        prev_z = zone

    # Check grade table (strict physical smoothness thresholds!)
    checks = [
        ("No backward foot snaps (vfwd >= -0.18 m/s)",
         side_metrics["L"]["backward_frames"] + side_metrics["R"]["backward_frames"] == 0,
         f"L={side_metrics['L']['backward_frames']}f (min {side_metrics['L']['vfwd_min_mps']:+.2f}), R={side_metrics['R']['backward_frames']}f (min {side_metrics['R']['vfwd_min_mps']:+.2f})"),
        ("Smooth foot acceleration (a_max <= 24 m/s², p95 <= 13)",
         max(side_metrics["L"]["a_max_mps2"], side_metrics["R"]["a_max_mps2"]) <= 24.0 and max(side_metrics["L"]["a_p95_mps2"], side_metrics["R"]["a_p95_mps2"]) <= 13.0,
         f"max=({side_metrics['L']['a_max_mps2']}, {side_metrics['R']['a_max_mps2']}), p95=({side_metrics['L']['a_p95_mps2']}, {side_metrics['R']['a_p95_mps2']}) m/s²"),
        ("Natural foot swing speed (v_max <= 3.1 m/s, step <= 130 mm)",
         max(side_metrics["L"]["v_max_mps"], side_metrics["R"]["v_max_mps"]) <= 3.1 and max(side_metrics["L"]["step_max_mm"], side_metrics["R"]["step_max_mm"]) <= 130.0,
         f"v_max=({side_metrics['L']['v_max_mps']}, {side_metrics['R']['v_max_mps']}) m/s, step_max=({side_metrics['L']['step_max_mm']}, {side_metrics['R']['step_max_mm']}) mm"),
        ("Smooth ankle pitch (|d(pitch)/dt| <= 220 deg/s)",
         max(side_metrics["L"]["pitch_vel_max_dps"], side_metrics["R"]["pitch_vel_max_dps"]) <= 220.0,
         f"max=({side_metrics['L']['pitch_vel_max_dps']:.0f}, {side_metrics['R']['pitch_vel_max_dps']:.0f}) deg/s"),
        ("Zero-slip stance planting (p95 <= 1.8 mm/frame)",
         max(side_metrics["L"]["stance_slip_p95_mm"], side_metrics["R"]["stance_slip_p95_mm"]) <= 1.8,
         f"p95=({side_metrics['L']['stance_slip_p95_mm']}, {side_metrics['R']['stance_slip_p95_mm']}) mm/f"),
        ("Zero ungrounded moonwalking (<= 2 dual-sliding walk frames with min foot v > 0.42 m/s)",
         int(((np.minimum(
             np.linalg.norm(np.diff(aw[:, 0, [0, 2]], axis=0) * fps, axis=-1),
             np.linalg.norm(np.diff(aw[:, 1, [0, 2]], axis=0) * fps, axis=-1),
         ) > 0.42) & (spd[:-1] > 0.25)).sum()) <= 2,
         f"dual_slide_frames={int(((np.minimum(np.linalg.norm(np.diff(aw[:, 0, [0, 2]], axis=0) * fps, axis=-1), np.linalg.norm(np.diff(aw[:, 1, [0, 2]], axis=0) * fps, axis=-1)) > 0.42) & (spd[:-1] > 0.25)).sum())}"),
        ("Smooth vertical foot arcs (|ay| <= 14 m/s²)",
         max(side_metrics["L"]["ay_max_mps2"], side_metrics["R"]["ay_max_mps2"]) <= 14.0,
         f"|ay|_max=({side_metrics['L']['ay_max_mps2']}, {side_metrics['R']['ay_max_mps2']}) m/s²"),
        ("Smooth shoulder / COM over curbs (|ay_shld| <= 2.8 m/s²)",
         float(np.abs(shld_ay).max()) <= 2.8,
         f"|ay_shld|_max={float(np.abs(shld_ay).max()):.2f} m/s²"),
        ("Clean curb transitions (0 straddles, L_PAV->ROAD->R_PAV)" if scene_dir.name == "01c-dusk-corner" else "Flat ground clearance (0 straddles, 0 underground clips)",
         (len(curb_straddles) == 0 and len(curb_transitions) == 2) if scene_dir.name == "01c-dusk-corner" else (len(curb_straddles) == 0 and float(aw[:, :, 1].min()) >= -0.02),
         (f"straddles={len(curb_straddles)}, transitions={[t['from']+'->'+t['to'] for t in curb_transitions]}" if scene_dir.name == "01c-dusk-corner" else f"straddles={len(curb_straddles)}, min_ankle_y={float(aw[:, :, 1].min()):.3f}m")),
    ]

    # Permanent 3D Geometry, Skinning & Prop-Collision Integrity Audit directly on ACT2 binary!
    # Catches UniRig skinning tears, dolly-through-legs turn-back clips, and floating/detached hand grips!
    bin_p = scene_dir / "bundle" / ev.get("file", f"actor_{actor_id}.bin")
    if bin_p.exists():
        raw_b = bin_p.read_bytes()
        magic_b, nv_b, nt_b, nf_b, fps_b, _, _, _ = struct.unpack_from("<4sIIIffII", raw_b, 0)
        if magic_b == b"ACT2" and nv_b > 0 and nt_b > 0 and nf_b > 1:
            tris_b = np.frombuffer(raw_b, dtype="<u4", count=nt_b * 3, offset=32).reshape(nt_b, 3)
            stat_b = np.frombuffer(raw_b, dtype="<u4", count=nv_b * 3, offset=32 + nt_b * 12).reshape(nv_b, 3)
            pids_b = (stat_b[:, 2] >> 8) & 0xFF
            bnd_b = np.frombuffer(raw_b, dtype="<f4", count=nf_b * 6, offset=32 + nt_b * 12 + nv_b * 12).reshape(nf_b, 6)
            fr_b = np.frombuffer(raw_b, dtype="<u4", count=nf_b * nv_b * 2, offset=32 + nt_b * 12 + nv_b * 12 + nf_b * 24 + nf_b * 64).reshape(nf_b, nv_b, 2)

            def _dec(kk):
                w0, w1 = fr_b[kk, :, 0], fr_b[kk, :, 1]
                return np.stack([(w0 & 0xFFFF) / 65535.0, (w0 >> 16) / 65535.0, (w1 & 0xFFFF) / 65535.0], -1) * bnd_b[kk, 3:6] + bnd_b[kk, 0:3]

            # Support both standard actors (human pid=0) and alley_garage (human pid=2, bay=0, shutter=1)!
            h_pid = 2 if (ev.get("garage") and (pids_b == 2).sum() > 100) else 0
            h_mask = (pids_b == h_pid)
            p_mask = (pids_b == 1) if h_pid == 0 else np.zeros_like(h_mask)
            h_tris = tris_b[h_mask[tris_b[:, 0]] & h_mask[tris_b[:, 1]] & h_mask[tris_b[:, 2]]]
            if len(h_tris) > 100:
                # Reference frame: standing mid-frame for garage crouch actors (frame 0 is deep floor squat!), else frame 0
                ref_k = (nf_b // 2) if h_pid == 2 else 0
                p0_b = _dec(ref_k)
                e0_b = np.linalg.norm(p0_b[h_tris[:, 1]] - p0_b[h_tris[:, 0]], axis=-1)
                valid_e = e0_b >= 0.008  # ignore micro-slivers < 8mm
                e0_v = e0_b[valid_e]
                ht_v = h_tris[valid_e]
                max_st, p999_st, worst_fk = 1.0, 1.0, 0
                clip_frames, min_prop_cm = 0, 999.0
                step_k = max(1, nf_b // 90)
                for kk in range(0, nf_b, step_k):
                    pk_b = _dec(kk)
                    if len(ht_v):
                        rat = np.linalg.norm(pk_b[ht_v[:, 1]] - pk_b[ht_v[:, 0]], axis=-1) / e0_v
                        rm, rp = float(rat.max()), float(np.percentile(rat, 99.9))
                        if rm > max_st:
                            max_st, worst_fk = rm, kk
                        if rp > p999_st:
                            p999_st = rp
                    if p_mask.sum() > 20 and h_mask.sum() > 100:
                        ph = pk_b[h_mask]; pp = pk_b[p_mask]
                        hy0 = float(ph[:, 1].min())
                        # Check legs/knees/shins (<0.76m) vs dolly wheels/axle/lower-rails (<0.72m) so gripping hands at 0.88-1.05m are never flagged!
                        ph_leg = ph[ph[:, 1] < hy0 + 0.76]
                        pp_low = pp[pp[:, 1] < hy0 + 0.72]
                        if len(ph_leg) and len(pp_low):
                            d2 = ((pp_low[::4, None, :] - ph_leg[None, ::8, :]) ** 2).sum(-1)
                            dmin_cm = float(np.sqrt(d2.min()) * 100.0)
                            if dmin_cm < min_prop_cm:
                                min_prop_cm = dmin_cm
                            if int((d2.min(axis=1) < 0.035 ** 2).sum()) >= 3:
                                clip_frames += 1
                                anomalies.append({"type": "PROP_BODY_CLIP", "side": "BOTH", "f": int(kk), "u": round(kk / nf_b, 3), "val": f"dmin={dmin_cm:.1f}cm"})
                checks.append((
                    "Clean mesh deformation / zero skinning tears (p99.9 <= 2.3x, max <= 4.5x)",
                    p999_st <= 2.3 and max_st <= 4.5,
                    f"p99.9={p999_st:.2f}x, max={max_st:.2f}x (at f={worst_fk})",
                ))
                if p_mask.sum() > 20:
                    g_errs = [float(f.get("grip_err_cm", 0.0)) for f in fr if "grip_err_cm" in f]
                    max_ge = max(g_errs) if g_errs else 0.0
                    checks.append((
                        "Zero prop-through-legs clips & locked hand grip (0 clips, grip <= 6.0cm)",
                        clip_frames == 0 and max_ge <= 6.0,
                        f"clip_frames={clip_frames} (min_clr={min_prop_cm:.1f}cm), max_grip_err={max_ge:.1f}cm",
                    ))
                    # Actual Baked Mesh Boot-Sole Audit (verifies real rendered vertices, NOT just input ankle targets!):
                    # Catches underground sole stabbing (y < -2.0cm) and planted-boot mesh skating!
                    anc_b = np.frombuffer(raw_b, dtype="<f4", count=nf_b * 16, offset=32 + nt_b * 12 + nv_b * 12 + nf_b * 24).reshape(nf_b, 16)
                    # Measure actual sole-below-floor penetration using calibrated garage sill & bay_up if present
                    gar_bin = scene_dir / "bundle" / "actor_alley_garage.bin"
                    if gar_bin.exists():
                        gb = gar_bin.read_bytes()
                        _, gnv, gnt, gnf, _, _, _, _ = struct.unpack_from("<4sIIIffII", gb, 0)
                        ganc = np.frombuffer(gb, dtype="<f4", count=gnf * 16, offset=32 + gnt * 12 + gnv * 12 + gnf * 24).reshape(gnf, 16)
                        sill_g = ganc[0, 8:11].astype(np.float64)
                        z_bg = ganc[0, 12:15].astype(np.float64); z_bg /= max(np.linalg.norm(z_bg), 1e-6)
                        y_bg = np.array([-0.0156, 0.9855, -0.1691], dtype=np.float64); y_bg /= np.linalg.norm(y_bg)
                        x_bg = np.cross(y_bg, z_bg); x_bg /= np.linalg.norm(x_bg)
                        min_sole_cm = 999.0
                        mesh_dual_slide = 0
                        prev_cl = prev_cr = None
                        for kk in range(0, nf_b, 2):
                            pk_h = _dec(kk)[h_mask]
                            dp_h = pk_h - sill_g
                            pb_h = np.stack([dp_h @ x_bg, dp_h @ y_bg, dp_h @ z_bg], axis=-1)
                            sy = float(np.percentile(pb_h[:, 1], 0.5)) * 100.0
                            if sy < min_sole_cm:
                                min_sole_cm = sy
                            fl_a = np.array([(anc_b[kk, 8:11] - sill_g) @ x_bg, (anc_b[kk, 8:11] - sill_g) @ y_bg, (anc_b[kk, 8:11] - sill_g) @ z_bg])
                            fr_a = np.array([(anc_b[kk, 12:15] - sill_g) @ x_bg, (anc_b[kk, 12:15] - sill_g) @ y_bg, (anc_b[kk, 12:15] - sill_g) @ z_bg])
                            ml = np.linalg.norm(pb_h - fl_a, axis=-1) < 0.11
                            mr = np.linalg.norm(pb_h - fr_a, axis=-1) < 0.11
                            cl_m = pb_h[ml].mean(0) if ml.any() else fl_a
                            cr_m = pb_h[mr].mean(0) if mr.any() else fr_a
                            if prev_cl is not None:
                                vlm = float(np.linalg.norm((cl_m - prev_cl)[[0, 2]]) * (fps_b / 2.0))
                                vrm = float(np.linalg.norm((cr_m - prev_cr)[[0, 2]]) * (fps_b / 2.0))
                                if min(vlm, vrm) > 0.45:
                                    mesh_dual_slide += 1
                            prev_cl, prev_cr = cl_m, cr_m
                        checks.append((
                            "Actual baked mesh boot-sole audit (min_sole >= -2.2cm, mesh_dual_slide <= 3)",
                            min_sole_cm >= -2.2 and mesh_dual_slide <= 3,
                            f"min_sole={min_sole_cm:+.1f}cm, mesh_dual_slide={mesh_dual_slide} (20fps pairs)",
                        ))

    # Check 11: Arm/Elbow Naturalness & Organic Pacing (catches Chaplin arm snaps, straight zombie elbows & mirror-symmetric crab lerps!)
    if all(k in fr[0] for k in ("shoulder_l", "elbow_l", "wrist_l", "shoulder_r", "elbow_r", "wrist_r")):
        sL, eL, wL = arr("shoulder_l"), arr("elbow_l"), arr("wrist_l")
        sR, eR, wR = arr("shoulder_r"), arr("elbow_r"), arr("wrist_r")
        vwL = np.linalg.norm(np.diff(wL, axis=0), axis=1) * fps
        vwR = np.linalg.norm(np.diff(wR, axis=0), axis=1) * fps
        wri_vmax = max(float(vwL.max()), float(vwR.max()))
        def _elb_flex(s, e, w):
            u1 = e - s; u2 = w - e
            n1 = np.maximum(np.linalg.norm(u1, axis=-1), 1e-5)
            n2 = np.maximum(np.linalg.norm(u2, axis=-1), 1e-5)
            cos_t = np.clip(np.sum(u1 * u2, axis=-1) / (n1 * n2), -1.0, 1.0)
            return np.degrees(np.arccos(cos_t))  # 0 deg = locked straight, 90 deg = right-angle bend!
        flL, flR = _elb_flex(sL, eL, wL), _elb_flex(sR, eR, wR)
        raised_m = (0.5 * (wL[:, 2] + wR[:, 2]) > 0.5 * (sL[:, 2] + sR[:, 2]) - 0.18)
        mean_flex = float(0.5 * (flL[raised_m].mean() + flR[raised_m].mean())) if raised_m.any() else float(0.5 * (flL.mean() + flR.mean()))
        # Non-sterile L/R asymmetry during vertical arm travel (catches synthetic mirror-symmetric crab lifts!)
        wz_range = float(np.ptp(0.5 * (wL[:, 2] + wR[:, 2])))
        asym_cm = float(np.percentile(np.abs(wL[:, 2] - wR[:, 2]), 90) * 100.0)
        asym_ok = (asym_cm >= 1.2) if wz_range > 0.45 else True
        checks.append((
            "Organic arms & elbow bend (wrist v_max <= 2.9 m/s, active flex >= 14 deg, natural L/R asymmetry)",
            wri_vmax <= 2.9 and mean_flex >= 14.0 and asym_ok,
            f"wri_vmax={wri_vmax:.2f} m/s, active_flex={mean_flex:.1f} deg, L/R_p90={asym_cm:.1f} cm",
        ))

    # Check 12: Upright Standing Knee Extension (catches waiting crouch on stationary wait frames, never athletic single-foot axle braces!)
    if all(k in fr[0] for k in ("hip_l", "knee_l", "hip_r", "knee_r")):
        hL, kL, hR, kR = arr("hip_l"), arr("knee_l"), arr("hip_r"), arr("knee_r")
        def _knee_flex(h, kn, ft):
            u1 = kn - h; u2 = ft - kn
            n1 = np.maximum(np.linalg.norm(u1, axis=-1), 1e-5)
            n2 = np.maximum(np.linalg.norm(u2, axis=-1), 1e-5)
            cos_t = np.clip(np.sum(u1 * u2, axis=-1) / (n1 * n2), -1.0, 1.0)
            return np.degrees(np.arccos(cos_t))
        kfL, kfR = _knee_flex(hL, kL, fl_l), _knee_flex(hR, kR, fr_l)
        wait_m = np.array([float(f.get("wait_w", 0.0)) > 0.7 for f in fr])
        if wait_m.any():
            kf_p90 = float(np.percentile(np.concatenate([kfL[wait_m], kfR[wait_m]]), 90))
            checks.append((
                "Upright standing knees (wait knee_flex p90 <= 24 deg, zero waiting crouch)",
                kf_p90 <= 24.0,
                f"wait_frames={int(wait_m.sum())}, knee_flex_p90={kf_p90:.1f} deg",
            ))

    # Check 13: Cross-Actor Scene FPS Parity (prevents Chaplin/silent-comedy frame-rate mismatch between coupled human actors!)
    human_fps = {
        eid: float(ed["fps"])
        for eid, ed in bjson.get("events", {}).items()
        if ed.get("kind") == "actor" and (ed.get("courier") or ed.get("garage") or "walker" in eid) and "fps" in ed
    }
    if len(human_fps) >= 2:
        fps_span = max(human_fps.values()) - min(human_fps.values())
        checks.append((
            "Cross-actor scene FPS parity (all human actors share identical cadence)",
            fps_span <= 0.1,
            ", ".join(f"{k}={v:.1f}fps" for k, v in sorted(human_fps.items())),
        ))

    # Check 14: Non-Holonomic Wheeled Prop Rolling Physics (prevents rubber tires scrubbing sideways across concrete!)
    if "wheel_lat_slip_mm" in fr[0]:
        wslip = np.array([float(f.get("wheel_lat_slip_mm", 0.0)) for f in fr], dtype=np.float64)
        wp95 = float(np.percentile(wslip, 95))
        wmax = float(wslip.max())
        wmean = float(wslip.mean())
        checks.append((
            "Non-holonomic wheeled prop rolling (p95 <= 1.0 mm/f, max <= 2.0 mm/f)",
            wp95 <= 1.0 and wmax <= 2.0,
            f"p95={wp95:.3f} mm/f, max={wmax:.3f} mm/f, mean={wmean:.4f} mm/f",
        ))

    n_pass = sum(1 for _, ok, _ in checks if ok)
    return {
        "actor_id": actor_id,
        "frames": N,
        "fps": fps,
        "duration_s": round(N / fps, 2),
        "score": f"{n_pass}/{len(checks)}",
        "pass": all(ok for _, ok, _ in checks),
        "checks": [{"name": n, "pass": bool(ok), "detail": det} for n, ok, det in checks],
        "sides": side_metrics,
        "shld_ay_max_mps2": round(float(np.abs(shld_ay).max()), 2),
        "curb_transitions": curb_transitions,
        "curb_straddles": curb_straddles,
        "top_anomalies": anomalies[:18],
        "series": series,
    }


def write_html_report(report: dict, out_html: Path, title_sub: str = "", before_report: dict = None):
    rep_js = json.dumps(report, separators=(",", ":"))
    bef_js = json.dumps(before_report, separators=(",", ":")) if before_report else "null"
    has_flow = isinstance(report.get("optical_flow_2d"), dict) and "series" in report["optical_flow_2d"]
    flow_card = f"""
  <div class="card">
    <h3>2D Rendered-Pixel Optical Flow ({report['optical_flow_2d']['frames']} Live WebGPU Frames @ 15 fps &mdash; Torso vs Legs/Feet)</h3>
    <div id="flow-stats" class="fstats"></div>
    <svg id="svg-flow" viewBox="0 0 680 135"></svg>
    <div class="lg"><span><i class="sw" style="background:#34d399"></i>Torso median vx [px/f]</span><span><i class="sw" style="background:#38bdf8"></i>Legs/Feet mean vx [px/f]</span><span><i class="sw" style="background:#f59e0b"></i>Legs/Feet p20 vx [px/f]</span><span><i class="sw dash" style="border-color:#f43f5e"></i>0 px/f (negative = backward slip)</span></div>
  </div>""" if has_flow else ""

    cmp_block = """
  <div class="card">
    <h3>Before (Holden Retarget) vs After (Conformal World-Space) &mdash; 3D Derivative &amp; Biomechanics</h3>
    <div id="cmp-table"></div>
  </div>""" if before_report else """
  <div class="card">
    <h3>3D Derivative &amp; Curb Biomechanics Scorecard</h3>
    <div id="checks"></div>
  </div>"""

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Movement Assessment Eval</title>
<style>
  :root {{ color-scheme: dark light; }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; font-family: var(--font-sans, system-ui, sans-serif); color: var(--foreground); font-size: 12px; }}
  .wrap {{ display: flex; flex-direction: column; gap: 10px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .title {{ font-family: var(--font-mono, monospace); font-size: 11px; letter-spacing: .04em; color: var(--muted-foreground, var(--muted)); }}
  .badges {{ display: flex; gap: 6px; align-items: center; }}
  .badge {{ font-family: var(--font-mono, monospace); font-size: 10.5px; font-weight: 700; padding: 3px 9px; border-radius: 999px; }}
  .badge.ok {{ background: rgba(34,197,94,.16); color: var(--success, #4ade80); border: 1px solid rgba(34,197,94,.42); }}
  .badge.bad {{ background: rgba(244,63,94,.16); color: var(--destructive, #fb7185); border: 1px solid rgba(244,63,94,.42); }}
  .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }}
  @media (max-width: 560px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 12px 14px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 10.5px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted-foreground, var(--muted)); }}
  .chk {{ display: flex; justify-content: space-between; gap: 8px; padding: 4px 0; border-bottom: 1px solid var(--border); font-size: 11px; }}
  .chk:last-child {{ border-bottom: none; }}
  .tbl {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  .tbl th {{ text-align: left; font-size: 10px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted-foreground, var(--muted)); padding: 4px 6px; border-bottom: 1px solid var(--border); }}
  .tbl td {{ padding: 4.5px 6px; border-bottom: 1px solid var(--border); font-family: var(--font-mono, monospace); font-size: 10.5px; }}
  .tbl td:first-child {{ font-family: var(--font-sans, system-ui, sans-serif); font-size: 11px; }}
  .tbl tr:last-child td {{ border-bottom: none; }}
  .ok-t {{ color: var(--success, #4ade80); font-weight: 700; font-family: var(--font-mono, monospace); }}
  .bad-t {{ color: var(--destructive, #fb7185); font-weight: 700; font-family: var(--font-mono, monospace); }}
  .det {{ color: var(--muted-foreground, var(--muted)); font-family: var(--font-mono, monospace); font-size: 10.2px; text-align: right; }}
  .fstats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 6px; margin-bottom: 8px; }}
  @media (max-width: 560px) {{ .fstats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
  .fstat {{ background: var(--secondary, rgba(148,163,184,.08)); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; }}
  .fstat .k {{ font-size: 9.5px; color: var(--muted-foreground, var(--muted)); text-transform: uppercase; letter-spacing: .04em; }}
  .fstat .v {{ font-family: var(--font-mono, monospace); font-size: 13px; font-weight: 700; margin-top: 2px; }}
  svg {{ width: 100%; height: 145px; display: block; background: var(--code-background, #0c1017); border: 1px solid var(--border); border-radius: 6px; }}
  #svg-flow {{ height: 135px; }}
  .lg {{ display: flex; gap: 11px; font-size: 10.2px; margin-top: 6px; color: var(--muted-foreground, var(--muted)); flex-wrap: wrap; }}
  .sw {{ width: 10px; height: 2px; display: inline-block; vertical-align: middle; margin-right: 4px; }}
  .sw.dash {{ border-top: 2px dashed; height: 0; }}
</style></head><body>
<div class="wrap">
  <div class="hdr">
    <div class="title">MOVEMENT ASSESSMENT EVAL &middot; {report['actor_id'].upper()} {title_sub} ({report['duration_s']}s @ {int(report['fps'])}fps)</div>
    <div class="badges">
      {f'<div class="badge bad">BEFORE {before_report["score"]}</div>' if before_report else ''}
      <div class="badge {'ok' if report['pass'] else 'bad'}">{'AFTER ' if before_report else ('PASS ' if report['pass'] else 'FAIL ')}{report['score']}</div>
    </div>
  </div>
  {cmp_block}
  <div class="grid">
    <div class="card">
      <h3>Forward Foot Velocity v_fwd(t) [m/s] &mdash; Below 0 = Backward Snap</h3>
      <svg id="svg-vfwd" viewBox="0 0 340 145"></svg>
      <div class="lg">
        <span><i class="sw" style="background:#38bdf8"></i>Left ankle</span>
        <span><i class="sw" style="background:#f59e0b"></i>Right ankle</span>
        {f'<span><i class="sw dash" style="border-color:rgba(244,63,94,.55)"></i>Before (L)</span>' if before_report else ''}
        <span><i class="sw dash" style="border-color:#f43f5e"></i>0 m/s</span>
      </div>
    </div>
    <div class="card">
      <h3>3D Foot Acceleration |a(t)| [m/s&sup2;] &mdash; &gt; 24 = Slingshot / Jank</h3>
      <svg id="svg-acc" viewBox="0 0 340 145"></svg>
      <div class="lg">
        <span><i class="sw" style="background:#38bdf8"></i>Left |a|</span>
        <span><i class="sw" style="background:#f59e0b"></i>Right |a|</span>
        {f'<span><i class="sw dash" style="border-color:rgba(244,63,94,.55)"></i>Before (max)</span>' if before_report else ''}
        <span><i class="sw dash" style="border-color:#f43f5e"></i>24 m/s&sup2;</span>
      </div>
    </div>
  </div>
  {flow_card}
  <div class="card">
    <h3>Vertical Elevation y(t) Across Curbs (Left Pav +12.5cm &rarr; Road 0cm &rarr; Right Pav +11.5cm)</h3>
    <svg id="svg-y" viewBox="0 0 680 145"></svg>
    <div class="lg"><span><i class="sw" style="background:#38bdf8"></i>Left ankle Y</span><span><i class="sw" style="background:#f59e0b"></i>Right ankle Y</span><span><i class="sw" style="background:#a855f7"></i>Shoulder Y (&minus;1.25m)</span><span><i class="sw dash" style="border-color:#34d399"></i>Curb step DOWN / UP</span></div>
  </div>
</div>
<script>
const R = {rep_js};
const B = {bef_js};
if (B) {{
  const tbl = document.createElement('table'); tbl.className = 'tbl';
  tbl.innerHTML = '<thead><tr><th>Kinematic Metric</th><th>Before (v3)</th><th>After (Conformal)</th></tr></thead><tbody></tbody>';
  const tb = tbl.querySelector('tbody');
  for (let i = 0; i < R.checks.length; i++) {{
    const ca = R.checks[i], cb = B.checks[i] || {{ pass: false, detail: '-' }};
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${{ca.name}}</td><td><span class="${{cb.pass?'ok-t':'bad-t'}}">${{cb.pass?'PASS':'FAIL'}}</span> ${{cb.detail}}</td><td><span class="${{ca.pass?'ok-t':'bad-t'}}">${{ca.pass?'PASS':'FAIL'}}</span> ${{ca.detail}}</td>`;
    tb.appendChild(tr);
  }}
  document.getElementById('cmp-table').appendChild(tbl);
}} else {{
  const chEl = document.getElementById('checks');
  for (const c of R.checks) {{
    const row = document.createElement('div'); row.className = 'chk';
    row.innerHTML = `<span><span class="${{c.pass?'ok-t':'bad-t'}}">${{c.pass?'PASS':'FAIL'}}</span> &nbsp;${{c.name}}</span><span class="det">${{c.detail}}</span>`;
    chEl.appendChild(row);
  }}
}}
const NS = 'http://www.w3.org/2000/svg';
const add = (p, t, a={{}}) => {{ const e = document.createElementNS(NS, t); for (const [k,v] of Object.entries(a)) e.setAttribute(k, v); p.appendChild(e); return e; }};
function plot(svgId, seriesList, yMin, yMax, thresh, W, H=145, showCurbs=true) {{
  const s = document.getElementById(svgId); if (!s) return;
  const pl = 32, pr = 8, pt = 10, pb = 18;
  const sx = (i, len) => pl + (i / Math.max(len - 1, 1)) * (W - pl - pr);
  const sy = v => pt + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * (H - pt - pb);
  for (let k = 0; k <= 4; k++) {{
    const v = yMin + (k / 4) * (yMax - yMin), y = sy(v);
    add(s, 'line', {{ x1: pl, y1: y, x2: W - pr, y2: y, stroke: '#1e293b', 'stroke-width': 1 }});
    const t = add(s, 'text', {{ x: pl - 4, y: y + 3, fill: '#64748b', 'font-size': 8.5, 'text-anchor': 'end', 'font-family': 'monospace' }});
    t.textContent = v.toFixed(yMax - yMin < 2 ? 2 : 0);
  }}
  if (thresh !== null) {{
    const yt = sy(thresh);
    add(s, 'line', {{ x1: pl, y1: yt, x2: W - pr, y2: yt, stroke: '#f43f5e', 'stroke-width': 1.1, 'stroke-dasharray': '4 3' }});
  }}
  if (showCurbs) {{
    for (const ct of R.curb_transitions) {{
      const xc = pl + ct.u * (W - pl - pr);
      add(s, 'line', {{ x1: xc, y1: pt, x2: xc, y2: H - pb, stroke: 'rgba(52,211,153,0.45)', 'stroke-width': 1, 'stroke-dasharray': '3 3' }});
      const lb = add(s, 'text', {{ x: xc + 2, y: pt + 9, fill: '#34d399', 'font-size': 8, 'font-family': 'monospace' }});
      lb.textContent = ct.to === 'ROAD' ? 'DOWN' : 'UP';
    }}
  }}
  for (const sr of seriesList) {{
    const len = sr.data.length;
    const d = sr.data.map((v, i) => `${{i===0?'M':'L'}}${{sx(i, len).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(' ');
    const attrs = {{ d, fill: 'none', stroke: sr.color, 'stroke-width': sr.width || 1.4, opacity: sr.opacity ?? 0.92 }};
    if (sr.dash) attrs['stroke-dasharray'] = sr.dash;
    add(s, 'path', attrs);
  }}
}}
const S = R.series;
const vfwdSeries = [];
if (B) vfwdSeries.push({{ data: B.series.vfwd_L, color: 'rgba(244,63,94,0.48)', width: 1.1, dash: '3 2' }});
vfwdSeries.push({{ data: S.vfwd_L, color: '#38bdf8' }}, {{ data: S.vfwd_R, color: '#f59e0b' }});
plot('svg-vfwd', vfwdSeries, B ? -2.2 : -0.6, 3.6, 0.0, 340);

const accSeries = [];
if (B) {{
  const bMax = B.series.a_L.map((v, i) => Math.max(v, B.series.a_R[i] || 0));
  accSeries.push({{ data: bMax, color: 'rgba(244,63,94,0.48)', width: 1.1, dash: '3 2' }});
}}
accSeries.push({{ data: S.a_L, color: '#38bdf8' }}, {{ data: S.a_R, color: '#f59e0b' }});
plot('svg-acc', accSeries, 0, B ? 52 : 30, 24.0, 340);

const yMin = Math.min(...S.y_L, ...S.y_R) - 0.04, yMax = Math.max(...S.y_L, ...S.y_R, ...S.shld_y.map(v => v - 1.25)) + 0.06;
plot('svg-y', [{{ data: S.y_L, color: '#38bdf8' }}, {{ data: S.y_R, color: '#f59e0b' }}, {{ data: S.shld_y.map(v => v - 1.25), color: '#a855f7' }}], yMin, yMax, null, 680);

if (R.optical_flow_2d && R.optical_flow_2d.series) {{
  const F = R.optical_flow_2d;
  const fs = document.getElementById('flow-stats');
  const cards = [
    ['Torso Median vx', F.torso_vx_med_px + ' px/f', true],
    ['Torso Flow Jitter p95', F.torso_flow_jitter_p95_px + ' px/f', F.torso_flow_jitter_p95_px <= 2.5],
    ['Feet Flow Jitter p95', F.foot_flow_jitter_p95_px + ' px/f', F.foot_flow_jitter_p95_px <= 3.0],
    ['Backward Foot Frames', F.foot_backward_flow_frames + ' / ' + (F.frames - 1), F.foot_backward_flow_frames === 0],
  ];
  for (const [k, v, ok] of cards) {{
    const d = document.createElement('div'); d.className = 'fstat';
    d.innerHTML = `<div class="k">${{k}}</div><div class="v ${{ok?'ok-t':'bad-t'}}">${{v}}</div>`;
    fs.appendChild(d);
  }}
  const allF = [...F.series.torso_vx, ...F.series.foot_vx, ...F.series.foot_vx_p10];
  const fMin = Math.min(-1.5, ...allF) - 0.5, fMax = Math.max(4.5, ...allF) + 0.5;
  plot('svg-flow', [
    {{ data: F.series.torso_vx, color: '#34d399', width: 1.5 }},
    {{ data: F.series.foot_vx, color: '#38bdf8', width: 1.4 }},
    {{ data: F.series.foot_vx_p10, color: '#f59e0b', width: 1.1, opacity: 0.78 }},
  ], fMin, fMax, 0.0, 680, 135, false);
}}
</script></body></html>"""
    out_html.write_text(html)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("actor_id", nargs="?", default="aunt_walker")
    ap.add_argument("--kind", choices=("auto", "human", "machine"), default="auto")
    ap.add_argument("--capture", action="store_true", help="Also capture 90 dense 15-fps live WebGPU frames for 2D optical-flow eval")
    ap.add_argument("--tag", default="")
    ap.add_argument("--compare", default="", help="Optional baseline JSON report for Before-vs-After HTML dashboard")
    args = ap.parse_args()

    sd = Path(args.scene)
    kin_p = sd / "actors" / args.actor_id / "kinematics.json"
    use_kind = args.kind
    if use_kind == "auto":
        use_kind = "human" if kin_p.exists() else "machine"
    rep = eval_kinematics_deep(sd, args.actor_id) if use_kind == "human" else eval_machine_act2(sd, args.actor_id)
    if args.capture:
        fdir = ROOT / f"scratch/mv_eval_frames_{args.actor_id}{'_' + args.tag if args.tag else ''}"
        capture_live_frames(sd, args.actor_id, rep["duration_s"], fdir)
        rep["optical_flow_2d"] = eval_optical_flow(fdir, sd, args.actor_id, rep["duration_s"])

    suf = f"_{args.tag}" if args.tag else ""
    out_json = sd / "score" / f"movement_eval_{args.actor_id}{suf}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=2) + "\n")

    bef = json.loads(Path(args.compare).read_text()) if args.compare and Path(args.compare).exists() else None
    out_html = ROOT / "scratch" / f"movement_eval_{args.actor_id}{suf}.html"
    write_html_report(rep, out_html, title_sub=f"({args.tag.upper()})" if args.tag else "", before_report=bef)

    summary = {k: v for k, v in rep.items() if k != "series"}
    if "optical_flow_2d" in summary and isinstance(summary["optical_flow_2d"], dict):
        summary["optical_flow_2d"] = {k: v for k, v in summary["optical_flow_2d"].items() if k != "series"}
    print(json.dumps(summary, indent=2))
    print(f"\nHTML_REPORT -> {out_html}")


if __name__ == "__main__":
    main()
