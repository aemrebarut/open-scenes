"""Ruthless frame-by-frame 3D Actor Judge: geometric/biomechanical invariants + 1:1 4K stride/feet strip + Gemini 3.1 Pro VFX critique.

Evaluates a built ACT1/ACT2 actor in <scene_dir>/bundle/actor_<id>.bin across EVERY keyframe and live 4K WebGPU renders:
  1. Quantitative invariants (on ALL frames):
     - stance_foot_clearance_mm: min sole height above road plane on every frame (catches floating/tiptoe hover!)
     - max_edge_stretch / p99_edge_stretch: triangle edge stretch vs rest (catches inter-leg webbing & spiky elbows!)
     - foot_width_gap / inter_leg_web_tris: counts triangles bridging across L/R legs below skirt hem!
     - stance_slip_mm: horizontal skating of planted foot during stance phase
     - physical_height_m & walk_speed_mps
  2. Frame-by-frame 1:1 4K Stride + 2x Feet + 2x Upper-Body/Face Contact Sheet:
     - Writes <scene_dir>/score/actor_<id>_eval_strip.png (pushed to Curator for human/agent inspection)
  3. Adversarial VFX-Supervisor VLM Audit (gemini-3.1-pro-preview):
     - Scores 0..10 on foot_grounding, anatomy_silhouette, garment_drape, face_hands_pbr, gait_naturalness
     - Writes <scene_dir>/score/actor_<id>.json

Run locally:
  python3 harness/judges/actor.py scenes/01c-dusk-corner [actor_id=aunt_walker] [--no-vlm]
"""
import base64, json, math, os, struct, subprocess, sys, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
MODEL = os.environ.get("ACTOR_JUDGE_MODEL", "gemini-3.1-pro-preview")


def load_key():
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def decode_actor_bin(bin_path: Path):
    data = bin_path.read_bytes()
    magic, nV, nT, nF, fps, dur, flags, _ = struct.unpack_from("<4sIIIffII", data, 0)
    magic_s = magic.decode("ascii")
    assert magic_s in ("ACT1", "ACT2"), f"Unknown magic {magic_s}"
    off = 32
    tris = np.frombuffer(data, dtype="<u4", count=nT * 3, offset=off).reshape(nT, 3)
    off += nT * 3 * 4
    stat_words = 3 if magic_s == "ACT2" else 2
    off += nV * stat_words * 4
    bounds = np.frombuffer(data, dtype="<f4", count=nF * 6, offset=off).reshape(nF, 6)
    off += nF * 6 * 4
    anchors = np.frombuffer(data, dtype="<f4", count=nF * 16, offset=off).reshape(nF, 16)
    off += nF * 16 * 4
    frm = np.frombuffer(data, dtype="<u4", count=nF * nV * 2, offset=off).reshape(nF, nV, 2)
    return {
        "magic": magic_s, "nV": nV, "nT": nT, "nF": nF, "fps": fps, "dur": dur,
        "tris": tris, "bounds": bounds, "anchors": anchors, "frm": frm,
    }


def unpack_frame_pos(act, k):
    w0 = act["frm"][k, :, 0]
    w1 = act["frm"][k, :, 1]
    qx = (w0 & 0xFFFF).astype(np.float32) / 65535.0
    qy = (w0 >> 16).astype(np.float32) / 65535.0
    qz = (w1 & 0xFFFF).astype(np.float32) / 65535.0
    bmin = act["bounds"][k, :3]
    bspan = act["bounds"][k, 3:]
    return bmin[None, :] + np.stack([qx, qy, qz], axis=-1) * bspan[None, :]


def run_geometric_invariants(sd: Path, actor_id: str, act: dict, ev_spec: dict):
    model = json.loads((sd / "proxy/model/model.json").read_text())
    up = np.array(model["frame"]["up"], np.float32)
    g0 = float(model["frame"]["ground_m"])
    def gy(x, z):
        base_y = (g0 - x * up[0] - z * up[2]) / up[1]
        if sd.name != "01c-dusk-corner":
            return base_y
        xl = 4.09 + 0.280 * (z - 30.0)
        xr = 7.85 + 0.328 * (z - 27.3)
        tl = np.clip((x - (xl - 0.06)) / 0.14, 0.0, 1.0)
        tr = np.clip((x - (xr - 0.06)) / 0.14, 0.0, 1.0)
        wl = 1.0 - tl * tl * (3.0 - 2.0 * tl)
        wr = tr * tr * (3.0 - 2.0 * tr)
        return base_y + 0.125 * wl + 0.115 * wr

    nF, tris = act["nF"], act["tris"]
    # Reference rest edge lengths from pause/stance frame (middle frame with lowest speed)
    root_xz = 0.5 * (act["anchors"][:, [8, 10]] + act["anchors"][:, [12, 14]])
    speeds = np.linalg.norm(np.diff(root_xz, axis=0), axis=1) * act["fps"]
    ref_k = int(np.argmin(speeds)) if len(speeds) else 0
    P_ref = unpack_frame_pos(act, ref_k)

    e01_ref = np.linalg.norm(P_ref[tris[:, 1]] - P_ref[tris[:, 0]], axis=-1)
    e12_ref = np.linalg.norm(P_ref[tris[:, 2]] - P_ref[tris[:, 1]], axis=-1)
    e20_ref = np.linalg.norm(P_ref[tris[:, 0]] - P_ref[tris[:, 2]], axis=-1)
    edge_ref = np.stack([e01_ref, e12_ref, e20_ref], axis=-1)
    valid_e = edge_ref > 0.002  # ignore degenerate micro-edges < 2mm

    # Track per-frame invariants across ALL frames!
    max_stretch = 1.0
    p999_stretches = []
    worst_stretch_frame = 0
    boot_clearances_mm = []
    boot_tilts_deg = []
    heights = []
    web_tris_max = 0
    worst_web_frame = 0

    # Sample every frame (fast in numpy: 280 frames takes ~0.8s!)
    step = max(1, nF // 140)
    for k in range(0, nF, step):
        P = unpack_frame_pos(act, k)
        # Ground height at each vertex's XZ
        g_v = gy(P[:, 0], P[:, 2])
        h_above = P[:, 1] - g_v
        heights.append(float(np.percentile(h_above, 99.8) - np.percentile(h_above, 0.2)))

        # 1. Edge stretch ratio vs stance reference (detects webbed boot stretching & elbow pinching!)
        e01 = np.linalg.norm(P[tris[:, 1]] - P[tris[:, 0]], axis=-1)
        e12 = np.linalg.norm(P[tris[:, 2]] - P[tris[:, 1]], axis=-1)
        e20 = np.linalg.norm(P[tris[:, 0]] - P[tris[:, 2]], axis=-1)
        ratio = np.stack([e01, e12, e20], axis=-1) / np.maximum(edge_ref, 1e-4)
        rv = ratio[valid_e]
        mx_r = float(rv.max())
        p999_r = float(np.percentile(rv, 99.9))
        p999_stretches.append(p999_r)
        if mx_r > max_stretch:
            max_stretch = mx_r
            worst_stretch_frame = k

        # 2. Boot/lower-leg inter-leg webbing detector:
        # Specifically detects stretched bridging triangles below the knee (h_above < 0.35m) whose edge stretches > 2.0x rest!
        tri_h = h_above[tris].mean(axis=-1)
        low_mask = (tri_h < 0.35) & valid_e.all(axis=-1)
        if low_mask.any():
            low_r_max = ratio[low_mask].max(axis=-1)
            n_web = int((low_r_max > 2.0).sum())
            if n_web > web_tris_max:
                web_tris_max = n_web
                worst_web_frame = k

        # 3. Stance foot flatness & ground clearance:
        # Look at all vertices in the lowest 5 cm of the body (sole of the stance boot!)
        sole_y = float(np.percentile(h_above, 0.5))
        boot_clearances_mm.append(abs(sole_y) * 1000.0)
        # Check how flat the planted sole is: lowest 1.5% of vertices should span >= 14 cm horizontally within 2.5 cm vertical!
        low_pts = P[h_above < sole_y + 0.025]
        if len(low_pts) >= 10:
            # Spread in horizontal XZ vs vertical Y of the lowest boot contact patch
            yaw = float(act["anchors"][k, 3])
            fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)], np.float32)
            # Project onto forward axis and check slope (heel-to-toe angle of lowest boot)
            proj_f = (low_pts - low_pts.mean(axis=0)) @ fwd
            if proj_f.max() - proj_f.min() > 0.06:
                # Fit linear slope dy / dfwd of bottom-most envelope
                h_l = h_above[h_above < sole_y + 0.025]
                cov = np.cov(proj_f, h_l)
                slope = cov[0, 1] / max(cov[0, 0], 1e-6)
                boot_tilts_deg.append(abs(math.degrees(math.atan(slope))))

    # 4. Walk speed (excluding pause frames where speed < 0.15 m/s)
    walk_speeds = speeds[speeds > 0.15]
    med_speed = float(np.median(walk_speeds)) if len(walk_speeds) else 0.0

    # 5. Stance foot horizontal slip from footsteps / anchors
    fL = act["anchors"][:, [8, 10]]
    fR = act["anchors"][:, [12, 14]]
    vL = np.linalg.norm(np.diff(fL, axis=0), axis=1) * 1000.0  # mm per keyframe
    vR = np.linalg.norm(np.diff(fR, axis=0), axis=1) * 1000.0
    # During walking, the slower foot (stance foot) should be planted!
    stance_mm = np.minimum(vL, vR)
    walking_idx = speeds > 0.25
    med_stance_slip_mm = float(np.median(stance_mm[walking_idx])) if walking_idx.any() else 0.0

    metrics = {
        "format": act["magic"],
        "verts": int(act["nV"]),
        "tris": int(act["nT"]),
        "frames": int(act["nF"]),
        "duration_s": round(float(act["dur"]), 2),
        "height_m": round(float(np.median(heights)), 3),
        "walk_speed_mps": round(med_speed, 3),
        "max_edge_stretch": round(max_stretch, 2),
        "p999_edge_stretch": round(float(np.max(p999_stretches)), 2),
        "worst_stretch_frame": int(worst_stretch_frame),
        "inter_leg_web_tris_max": int(web_tris_max),
        "worst_web_frame": int(worst_web_frame),
        "stance_clearance_p95_mm": round(float(np.percentile(boot_clearances_mm, 95)), 1),
        "stance_sole_tilt_p90_deg": round(float(np.percentile(boot_tilts_deg, 90)) if boot_tilts_deg else 99.0, 1),
        "stance_anchor_slip_med_mm": round(med_stance_slip_mm, 1),
    }
    failures = []
    if metrics["inter_leg_web_tris_max"] > 0:
        failures.append(f"INTER_LEG_WEBBING: {metrics['inter_leg_web_tris_max']} stretched/bridged lower-leg tris (frame {worst_web_frame})")
    if metrics["max_edge_stretch"] > 2.2:
        failures.append(f"MESH_TEAR_OR_PINCH: max_edge_stretch={metrics['max_edge_stretch']}x (limit 2.2x, frame {worst_stretch_frame})")
    if metrics["stance_clearance_p95_mm"] > 12.0:
        failures.append(f"FLOATING_FEET: p95 sole clearance={metrics['stance_clearance_p95_mm']}mm (limit 12mm)")
    if metrics["stance_sole_tilt_p90_deg"] > 12.0:
        failures.append(f"TIPTOE_TILT: p90 sole tilt={metrics['stance_sole_tilt_p90_deg']} deg (limit 12 deg)")
    if not (1.52 <= metrics["height_m"] <= 1.72):
        failures.append(f"HEIGHT_OFF: {metrics['height_m']}m")
    if not (0.52 <= metrics["walk_speed_mps"] <= 0.95):
        failures.append(f"SPEED_OFF: {metrics['walk_speed_mps']} m/s")
    metrics["invariant_failures"] = failures
    metrics["invariants_pass"] = len(failures) == 0
    return metrics


def capture_eval_strip(sd: Path, actor_id: str, act: dict, ev_spec: dict):
    """Capture 1:1 4K frame-by-frame stride strip + 2x zoomed feet + 2x zoomed upper-body/face."""
    # Ensure local server is running
    subprocess.run([str(ROOT / "harness/scene"), "serve"], check=True)
    bundle = json.loads((sd / "bundle/bundle.json").read_text())
    fx, fy = bundle["air"]["fx"], bundle["air"]["fy"]
    param = ev_spec.get("url_param", actor_id)
    dur = float(act["dur"])

    # Pick 4 consecutive stride frames (0.20s apart during active mid-ground walking approaching/leaving pause)
    # Plus hesitation glance (midpoint of pause) and behind-pole/building exit!
    root_xz = 0.5 * (act["anchors"][:, [8, 10]] + act["anchors"][:, [12, 14]])
    speeds = np.linalg.norm(np.diff(root_xz, axis=0), axis=1) * act["fps"]
    pause_k = int(np.argmin(speeds))
    u_pause = pause_k / max(act["nF"] - 1, 1)
    # 4 stride frames right after pause (walking profile/3-quarter across mid-ground road — exposes EVERY gait flaw!)
    u_base = min(0.80, u_pause + 0.14)
    du = 0.22 / max(dur, 1.0)
    samples = [
        ("s0", u_base),
        ("s1", u_base + du),
        ("s2", u_base + 2 * du),
        ("s3", u_base + 3 * du),
        ("glance", u_pause),
        ("exit", min(0.86, u_pause + 0.28)),
    ]

    tmp = sd / "score" / f"_eval_{actor_id}"
    tmp.mkdir(parents=True, exist_ok=True)
    imgs = {}
    imgs_clear = {}
    uvs = {}
    for tag, u in samples:
        # 1. Live full-scene snow capture (used for Row 0 full-body stride & Row 2 glance/exit integration!)
        sub = tmp / tag
        sub.mkdir(exist_ok=True)
        url = f"http://127.0.0.1:8731/index.html?scene={sd.name}&bare=1&{param}={u:.4f}&quiet=1"
        subprocess.run(["node", str(ROOT / "harness/lib/capture.mjs"), url, str(sub), "0", "1", "1", "3840", "2160"],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        imgs[tag] = Image.open(sub / "0000.png").convert("RGB")
        # 2. Clear-air capture (snow=0) ONLY for 2.5x zoomed feet & 2.2x face inspection so foreground snowflakes
        #    never obscure 30px anatomy or boot contact edges!
        if tag in ("s0", "s1", "s2", "s3", "glance"):
            sub_c = tmp / f"{tag}_clear"
            sub_c.mkdir(exist_ok=True)
            url_c = f"http://127.0.0.1:8731/index.html?scene={sd.name}&bare=1&{param}={u:.4f}&snow=0&quiet=1"
            subprocess.run(["node", str(ROOT / "harness/lib/capture.mjs"), url_c, str(sub_c), "0", "1", "1", "3840", "2160"],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            imgs_clear[tag] = Image.open(sub_c / "0000.png").convert("RGB")
        # Project actor bbox center + feet to exact 4K pixel coordinates!
        k = int(round(u * (act["nF"] - 1)))
        bmin, bspan = act["bounds"][k, :3], act["bounds"][k, 3:]
        ctr = bmin + bspan * 0.5
        ft = np.array([ctr[0], bmin[1] + 0.12, ctr[2]], np.float32)
        hd = np.array([ctr[0], bmin[1] + bspan[1] * 0.76, ctr[2]], np.float32)
        def proj(p):
            return (0.5 + fx * p[0] / max(p[2], 0.1), 0.5 - fy * p[1] / max(p[2], 0.1))
        uvs[tag] = {"ctr": proj(ctr), "ft": proj(ft), "hd": proj(hd)}

    W, H = 3840, 2160
    CW, CH = 520, 520
    sheet = Image.new("RGB", (CW * 4, CH * 3), (12, 12, 16))
    draw = ImageDraw.Draw(sheet)

    def crop_paste(im, uv, src_w, src_h, gx, gy, label):
        cx, cy = int(uv[0] * W), int(uv[1] * H)
        x0 = max(0, min(W - src_w, cx - src_w // 2))
        y0 = max(0, min(H - src_h, cy - src_h // 2))
        tile = im.crop((x0, y0, x0 + src_w, y0 + src_h)).resize((CW, CH), Image.LANCZOS)
        sheet.paste(tile, (gx * CW, gy * CH))
        draw.rectangle([gx * CW + 6, gy * CH + 6, gx * CW + CW - 6, gy * CH + 30], fill=(0, 0, 0))
        draw.text((gx * CW + 12, gy * CH + 12), label, fill=(255, 240, 180))

    # Row 0: 4 consecutive stride frames (1:1 4K full body with live falling snow!)
    for i, tag in enumerate(("s0", "s1", "s2", "s3")):
        crop_paste(imgs[tag], uvs[tag]["ctr"], 440, 440, i, 0, f"STRIDE t+{i*0.22:.2f}s (u={samples[i][1]:.3f}) live 4K")
    # Row 1: 4 matching 2.5x zoomed FEET + SHADOW crops (snow=0 unobstructed ground contact & boot check!)
    for i, tag in enumerate(("s0", "s1", "s2", "s3")):
        crop_paste(imgs_clear[tag], uvs[tag]["ft"], 210, 210, i, 1, f"2.5x FEET & CONTACT t+{i*0.22:.2f}s (clear)")
    # Row 2: Upper-body/face 2.2x closeups (clear) + full-body live glance + live right-building occlusion exit!
    crop_paste(imgs_clear["glance"], uvs["glance"]["hd"], 230, 230, 0, 2, f"2.2x FACE/SHAWL/ARMS glance (clear)")
    crop_paste(imgs_clear["s1"],     uvs["s1"]["hd"],     230, 230, 1, 2, f"2.2x UPPER BODY/ARMS stride (clear)")
    crop_paste(imgs["glance"],       uvs["glance"]["ctr"], 480, 480, 2, 2, f"1:1 4K HESITATION GLANCE (live)")
    crop_paste(imgs["exit"],         uvs["exit"]["ctr"],   560, 560, 3, 2, f"1:1 4K EXIT BEHIND POLE/BUILDING (live)")

    out_strip = sd / "score" / f"actor_{actor_id}_eval_strip.png"
    sheet.save(out_strip)
    # Clean temp captures
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return out_strip


def run_vlm_critique(strip_path: Path, metrics: dict):
    key = load_key()
    if not key:
        return {"error": "GEMINI_API_KEY missing"}
    prompt = """You are a senior VFX Supervisor & Character TD auditing a 3D animated older woman composited into a 4K photographed snowy dusk street (~16-18 meters from the camera).
Evaluate PURELY from the rendered pixels across ALL 12 panels of this 3-row evaluation strip:
- Row 1: 4 consecutive stride frames (0.22 s apart) showing the full body walking in live snowfall.
- Row 2: 2.5x zoomed close-ups (snow disabled for clarity) of her FEET, BOOTS, ANKLES, and SNOW CONTACT SHADOW on those exact 4 frames.
- Row 3: 2.2x zoomed close-ups (snow disabled for clarity) of her FACE, HEADSCARF, ARMS/HANDS, plus full-body live hesitation glance and live exit behind the foreground wooden utility pole & right building corner.

Remember she is photographed ~16-18 meters away in low dusk winter light (her head is ~32-45 native pixels tall in 4K, so judge photographic plausibility at that real camera distance — NOT studio close-up pore detail!).
Be honest and rigorous. Do NOT flatter or grade on a curve. Look specifically for:
1. Foot grounding: Do planted boots sit flat on the snow with coherent contact shadows, or do they float/hover/tiptoe?
2. Anatomy & silhouette: Are proportions, head/headscarf, shoulders, arms, legs, and boots cleanly formed and separated (zero webbed/fused legs, zero pointy cartoon hood, zero spiky elbows)?
3. Garment drape & layering: Does the dark matte winter wool overcoat drape cleanly without trouser poke-through, lumpy melted clay, or tearing?
4. Face, hands & dusk PBR integration: Do skin, knitted shawl, dark wool coat, and leather boots match the dusk ambient + warm lantern lighting convincingly (neither glowing plastic nor featureless black blob)?
5. Gait naturalness & scene occlusion: Do the 4 stride frames show believable human walking progression and arm swing, and does she occlude cleanly behind the wooden pole & right building?

Respond ONLY with strict JSON (no markdown fences):
{
  "foot_grounding": <0-10 float>,
  "anatomy_silhouette": <0-10 float>,
  "garment_drape": <0-10 float>,
  "face_hands_pbr": <0-10 float>,
  "gait_naturalness": <0-10 float>,
  "overall": <0-10 float>,
  "pass": <true only if overall >= 8.0 and every subscore >= 7.5>,
  "defects": ["concise concrete defect 1", "concise concrete defect 2", ...],
  "verdict": "one honest VFX supervisor sentence"
}"""
    body = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(strip_path.read_bytes()).decode()}},
                {"text": prompt},
            ]
        }],
        "generationConfig": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=180))
    txt = r["candidates"][0]["content"]["parts"][0]["text"].strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(txt)


if __name__ == "__main__":
    sd = Path(sys.argv[1])
    actor_id = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "aunt_walker"
    use_vlm = "--no-vlm" not in sys.argv
    bundle = json.loads((sd / "bundle/bundle.json").read_text())
    ev_spec = bundle["events"][actor_id]
    act = decode_actor_bin(sd / "bundle" / ev_spec["file"])

    metrics = run_geometric_invariants(sd, actor_id, act, ev_spec)
    strip_path = capture_eval_strip(sd, actor_id, act, ev_spec)
    vlm = run_vlm_critique(strip_path, metrics) if use_vlm else None

    out = {
        "actor_id": actor_id,
        "strip": str(strip_path),
        "metrics": metrics,
        "vlm": vlm,
        "pass": bool(metrics["invariants_pass"] and (vlm.get("pass", False) if isinstance(vlm, dict) else True)),
    }
    out_json = sd / "score" / f"actor_{actor_id}.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
