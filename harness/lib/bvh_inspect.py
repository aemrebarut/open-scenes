#!/usr/bin/env python3
"""Raw BVH Mocap Diagnostic Inspector (`harness/lib/bvh_inspect.py`).

Inspects ANY Cartwheel Comic 4 or optical mocap BVH BEFORE retargeting:
  - Detects raw tracking glitches (ankle |a| > 35 m/s^2 or v > 3.6 m/s)
  - Detects monocular "parachuting" foot landings where BOTH feet float > 2.2 cm above floor
  - Exports an interactive HTML5 Canvas slow-mo skeleton player (1.0x / 0.25x / scrub) + optional MP4

Usage:
  python3 harness/lib/bvh_inspect.py <path.bvh> [--out scratch/bvh_inspect] [--mp4] [--start 0] [--end -1]
"""
import argparse, json, math, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def parse_bvh_30fps(path: Path):
    lines = path.read_text().splitlines()
    joints, stack = [], []
    i = 0
    while i < len(lines):
        toks = lines[i].strip().split()
        if not toks:
            i += 1
            continue
        if toks[0] in ("ROOT", "JOINT"):
            joints.append({"name": toks[1], "parent": stack[-1] if stack else -1, "offset": [0.0, 0.0, 0.0], "channels": []})
            stack.append(len(joints) - 1)
        elif toks[0] == "End":
            joints.append({"name": joints[stack[-1]]["name"] + "_End", "parent": stack[-1], "offset": [0.0, 0.0, 0.0], "channels": []})
            stack.append(len(joints) - 1)
        elif toks[0] == "OFFSET":
            joints[stack[-1]]["offset"] = [float(x) for x in toks[1:4]]
        elif toks[0] == "CHANNELS":
            joints[stack[-1]]["channels"] = toks[2:2 + int(toks[1])]
        elif toks[0] == "}":
            stack.pop()
        elif toks[0] == "MOTION":
            i += 1
            break
        i += 1
    nf = int(lines[i].split()[1]); i += 1
    ft = float(lines[i].split()[2]); i += 1
    fps_raw = round(1.0 / max(ft, 1e-5))
    step = 2 if fps_raw >= 55 else 1
    fps = fps_raw / step
    data = np.array([[float(x) for x in lines[i + k].split()] for k in range(0, nf, step)], np.float32)

    def euler_mat(ang, order):
        M = np.eye(3, dtype=np.float32)
        for a, ax in zip(ang, order):
            r = math.radians(a); c, s = math.cos(r), math.sin(r)
            if ax == "X": R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]], np.float32)
            elif ax == "Y": R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
            else: R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
            M = M @ R
        return M

    N, J = len(data), len(joints)
    pos = np.zeros((N, J, 3), np.float32)
    rot = np.zeros((N, J, 3, 3), np.float32)
    for f in range(N):
        col = 0
        for idx, j in enumerate(joints):
            p = j["parent"]; off = np.array(j["offset"], np.float32); ch = j["channels"]
            vals = data[f, col:col + len(ch)]; col += len(ch)
            t = off.copy(); ra, ro = [], []
            for c, v in zip(ch, vals):
                if c == "Xposition": t[0] = v
                elif c == "Yposition": t[1] = v
                elif c == "Zposition": t[2] = v
                elif c.endswith("rotation"): ra.append(v); ro.append(c[0])
            Rl = euler_mat(ra, ro) if ra else np.eye(3, dtype=np.float32)
            if p < 0: pos[f, idx] = t; rot[f, idx] = Rl
            else: pos[f, idx] = pos[f, p] + rot[f, p] @ t; rot[f, idx] = rot[f, p] @ Rl

    # Auto-detect cm vs m scale (if pelvis height > 10 -> cm -> divide by 100)
    if np.median(np.abs(pos[:, 0, 1])) > 10.0:
        pos /= 100.0
    return joints, pos, float(fps)


def find_joint(jn, candidates):
    for c in candidates:
        if c in jn:
            return jn[c]
    low = {k.lower(): v for k, v in jn.items()}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bvh")
    ap.add_argument("--out", default="scratch/bvh_inspect")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--mp4", action="store_true")
    args = ap.parse_args()

    bvh_p = Path(args.bvh)
    joints, pos, fps = parse_bvh_30fps(bvh_p)
    jn = {j["name"]: idx for idx, j in enumerate(joints)}
    N = len(pos)
    f0 = max(0, args.start)
    f1 = N if args.end < 0 else min(N, args.end)

    la = find_joint(jn, ["left_ankle", "Foot_L", "LeftFoot", "foot_l"])
    ra = find_joint(jn, ["right_ankle", "Foot_R", "RightFoot", "foot_r"])
    lt = find_joint(jn, ["left_foot", "Toes_L", "LeftToeBase", "ball_l"]) or la
    rt = find_joint(jn, ["right_foot", "Toes_R", "RightToeBase", "ball_r"]) or ra
    pelv = 0

    # Determine dominant horizontal travel axis for side-view projection
    dp = pos[f1 - 1, pelv] - pos[f0, pelv]
    travel = np.array([dp[0], dp[2]], np.float32)
    tn = float(np.linalg.norm(travel))
    t_dir = travel / tn if tn > 0.25 else np.array([1.0, 0.0], np.float32)

    # Compute ankle velocities & accelerations for glitch detection
    glitches = []
    floats = []
    if la is not None and ra is not None:
        vL = np.linalg.norm(np.diff(pos[:, la], axis=0), axis=1) * fps
        vR = np.linalg.norm(np.diff(pos[:, ra], axis=0), axis=1) * fps
        aL = np.linalg.norm(np.diff(pos[:, la], n=2, axis=0), axis=1) * (fps * fps)
        aR = np.linalg.norm(np.diff(pos[:, ra], n=2, axis=0), axis=1) * (fps * fps)
        for f in range(f0 + 1, f1 - 1):
            mx_a = max(float(aL[f - 1]), float(aR[f - 1]))
            mx_v = max(float(vL[f - 1]), float(vR[f - 1]))
            if mx_a > 32.0 or mx_v > 3.6:
                glitches.append({"f": f, "t": round(f / fps, 2), "a_max": round(mx_a, 1), "v_max": round(mx_v, 2)})
        floor_y = float(np.percentile(np.minimum(pos[f0:f1, lt, 1], pos[f0:f1, rt, 1]), 8))
        ank_off = float(np.percentile(np.minimum(pos[f0:f1, la, 1], pos[f0:f1, ra, 1]), 12)) - floor_y
        for f in range(f0, f1):
            lc = min(float(pos[f, lt, 1]) - floor_y, float(pos[f, la, 1]) - floor_y - ank_off)
            rc = min(float(pos[f, rt, 1]) - floor_y, float(pos[f, ra, 1]) - floor_y - ank_off)
            if min(lc, rc) > 0.025:
                floats.append({"f": f, "t": round(f / fps, 2), "min_clear_cm": round(min(lc, rc) * 100, 1)})
    else:
        floor_y = float(pos[f0:f1, :, 1].min())
        ank_off = 0.05

    # Build lightweight skeleton subset (all non-End joints without fingers for clean rendering)
    keep = [idx for idx, j in enumerate(joints) if not j["name"].endswith("_End") and not any(k in j["name"].lower() for k in ("thumb", "index", "middle", "ring", "pinky", "hand_end"))]
    kmap = {old: new for new, old in enumerate(keep)}
    edges = [[kmap[joints[old]["parent"]], new] for new, old in enumerate(keep) if joints[old]["parent"] in kmap]
    sub = pos[f0:f1, keep, :]
    # Project [x, z] onto travel direction for side view
    x_proj = sub[:, :, 0] * t_dir[0] + sub[:, :, 2] * t_dir[1]
    y_proj = sub[:, :, 1] - floor_y
    frames_2d = [[[round(float(x_proj[t, j]), 3), round(float(y_proj[t, j]), 3)] for j in range(len(keep))] for t in range(len(sub))]

    out_base = Path(args.out)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "bvh": str(bvh_p),
        "fps": fps,
        "frames": f1 - f0,
        "duration_s": round((f1 - f0) / fps, 2),
        "floor_y_m": round(floor_y, 4),
        "glitch_count": len(glitches),
        "glitch_samples": glitches[:12],
        "both_feet_float_frames": len(floats),
        "float_samples": floats[:12],
    }
    Path(f"{out_base}.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Write interactive HTML5 Canvas player
    payload = {"fps": fps, "f0": f0, "edges": edges, "names": [joints[k]["name"] for k in keep],
               "la": kmap.get(la, -1), "ra": kmap.get(ra, -1), "lt": kmap.get(lt, -1), "rt": kmap.get(rt, -1),
               "ank_off": round(ank_off, 4), "glitch_set": [g["f"] for g in glitches], "frames": frames_2d}
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>BVH Inspector — {bvh_p.name}</title>
<style>
  :root {{ color-scheme: dark light; }} * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; font-family: var(--font-sans, system-ui, sans-serif); color: var(--foreground); font-size: 12px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: var(--radius, 10px); padding: 12px 14px; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .ttl {{ font-family: var(--font-mono, monospace); font-size: 10.5px; color: var(--muted-foreground, var(--muted)); text-transform: uppercase; }}
  .pill {{ font-family: var(--font-mono, monospace); font-size: 10px; font-weight: 700; padding: 2px 8px; border-radius: 999px; background: rgba(34,197,94,.16); color: #4ade80; border: 1px solid rgba(34,197,94,.4); }}
  .pill.bad {{ background: rgba(244,63,94,.16); color: #fb7185; border-color: rgba(244,63,94,.4); }}
  canvas {{ width: 100%; height: 260px; display: block; background: #0b0f17; border: 1px solid var(--border); border-radius: 8px; }}
  .ctrls {{ display: flex; align-items: center; gap: 8px; margin-top: 8px; flex-wrap: wrap; }}
  button {{ background: var(--secondary, #1e293b); color: var(--foreground, #e2e8f0); border: 1px solid var(--border, #334155); border-radius: 6px; padding: 4px 10px; font-size: 11px; cursor: pointer; font-family: var(--font-mono, monospace); }}
  button.act {{ background: var(--primary, #38bdf8); color: #090d14; border-color: transparent; font-weight: 700; }}
  input[type=range] {{ flex: 1; min-width: 140px; accent-color: #38bdf8; }}
</style></head><body>
<div class="card">
  <div class="hdr"><div class="ttl">RAW BVH INSPECTOR &middot; {bvh_p.name} ({f1-f0}f @ {fps:.0f}fps)</div><div id="pill" class="pill">OK</div></div>
  <canvas id="cv" width="700" height="260"></canvas>
  <div class="ctrls">
    <button id="play" class="act">Pause</button>
    <button id="s1" class="act">1.0x</button>
    <button id="s025">0.25x</button>
    <input id="sc" type="range" min="0" max="{len(frames_2d)-1}" value="0">
    <span id="lbl" style="font-family:monospace;font-size:10.5px;min-width:90px;text-align:right">f={f0}</span>
  </div>
</div>
<script>
const D = {json.dumps(payload, separators=(',',':'))};
const GSET = new Set(D.glitch_set);
const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const sc = document.getElementById('sc'), lbl = document.getElementById('lbl'), pill = document.getElementById('pill');
let cur = 0, playing = true, speed = 0.5, lastTs = 0;
function draw(idx) {{
  const fr = D.frames[idx], rf = D.f0 + idx, W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  const px = fr[0][0], scale = 112;
  const sx = x => W * 0.48 + (x - px) * scale, sy = y => H - 38 - y * scale;
  ctx.strokeStyle = '#34d399'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(0, sy(0)); ctx.lineTo(W, sy(0)); ctx.stroke();
  for (const [a, b] of D.edges) {{
    const nm = D.names[b].toLowerCase();
    ctx.strokeStyle = nm.includes('left') || nm.endsWith('_l') ? '#38bdf8' : (nm.includes('right') || nm.endsWith('_r') ? '#f59e0b' : '#cbd5e1');
    ctx.lineWidth = 2.6; ctx.lineCap = 'round';
    ctx.beginPath(); ctx.moveTo(sx(fr[a][0]), sy(fr[a][1])); ctx.lineTo(sx(fr[b][0]), sy(fr[b][1])); ctx.stroke();
  }}
  let mc = 0;
  if (D.lt >= 0 && D.rt >= 0) {{
    const lc = Math.min(fr[D.lt][1], fr[D.la][1] - D.ank_off), rc = Math.min(fr[D.rt][1], fr[D.ra][1] - D.ank_off);
    mc = Math.min(lc, rc);
  }}
  const bad = GSET.has(rf) || mc > 0.025;
  pill.className = bad ? 'pill bad' : 'pill';
  pill.textContent = GSET.has(rf) ? 'GLITCH FRAME' : (mc > 0.025 ? 'FLOATING +' + (mc*100).toFixed(1) + 'cm' : 'GROUNDED');
  lbl.textContent = `f=${{rf}} (${{(rf/D.fps).toFixed(2)}}s)`; sc.value = idx;
}}
document.getElementById('play').onclick = e => {{ playing = !playing; e.target.textContent = playing ? 'Pause' : 'Play'; e.target.classList.toggle('act', playing); }};
document.getElementById('s1').onclick = () => {{ speed = 1.0; document.getElementById('s1').classList.add('act'); document.getElementById('s025').classList.remove('act'); }};
document.getElementById('s025').onclick = () => {{ speed = 0.25; document.getElementById('s025').classList.add('act'); document.getElementById('s1').classList.remove('act'); }};
sc.oninput = () => {{ cur = +sc.value; playing = false; document.getElementById('play').textContent = 'Play'; document.getElementById('play').classList.remove('act'); draw(cur); }};
draw(0);
requestAnimationFrame(function tick(ts) {{ if (playing && ts - lastTs > (1000 / D.fps) / speed) {{ cur = (cur + 1) % D.frames.length; draw(cur); lastTs = ts; }} requestAnimationFrame(tick); }});
</script></body></html>"""
    Path(f"{out_base}.html").write_text(html)

    if args.mp4:
        fdir = out_base.parent / f"{out_base.name}_tmp"
        fdir.mkdir(parents=True, exist_ok=True)
        W, H = 720, 320
        for t, fr in enumerate(frames_2d):
            im = Image.new("RGB", (W, H), (11, 15, 23))
            dr = ImageDraw.Draw(im)
            px = fr[0][0]; sc = 122.0
            sx = lambda x: int(W * 0.48 + (x - px) * sc)
            sy = lambda y: int(H - 48 - y * sc)
            dr.line([(0, sy(0)), (W, sy(0))], fill=(52, 211, 153), width=2)
            for a, b in edges:
                nm = joints[keep[b]]["name"].lower()
                col = (56, 189, 248) if ("left" in nm or nm.endswith("_l")) else ((245, 158, 11) if ("right" in nm or nm.endswith("_r")) else (203, 213, 225))
                dr.line([(sx(fr[a][0]), sy(fr[a][1])), (sx(fr[b][0]), sy(fr[b][1]))], fill=col, width=3)
            dr.text((12, 10), f"{bvh_p.name} f={f0+t} ({(f0+t)/fps:.2f}s)", fill=(226, 232, 240))
            im.save(fdir / f"{t:04d}.png")
        subprocess.run(["ffmpeg", "-y", "-framerate", str(int(round(fps))), "-i", str(fdir / "%04d.png"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", f"{out_base}.mp4"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for p in fdir.glob("*.png"): p.unlink()
        fdir.rmdir()

    print(json.dumps(summary, indent=2))
    print(f"HTML -> {out_base}.html")


if __name__ == "__main__":
    main()
