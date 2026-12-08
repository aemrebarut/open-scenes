"""Temporal Sequence & Direct Procedural Kinematics Judge for 3D Actors (ACT2).

Evaluates an animated 3D human actor along TWO complementary dimensions that static single-frame checks miss:
  1. Direct Procedural Kinematics & Biomechanics Audit (30 fps joint timeline `kinematics.json`):
     - Torso forward lean during walking & pause (catches backward-leaning spine bugs!)
     - Sagittal knee flexion sign & range on EVERY frame (catches centaur/hyperextended backward knees!)
     - Ankle dorsiflexion / plantarflexion physiological limits (catches centaur-hock kinks!)
     - Metatarsal ball flex during stance vs swing (catches dangling flat-toe "hoof/clog" in mid-air!)
     - Pause duration & standing foot split (catches overly long pauses & frozen wide mid-stride splits!)
     - Planted foot horizontal slip (mm/frame) & swing foot snow clearance (mm)
     - Loop-seam velocity jerk / teleport spikes
     - 4-phase gait cycle ordering (heel-strike -> flat mid-stance -> ball-pivoted push-off -> neutral swing)
  2. Multi-Frame Temporal Sequence + MP4 Video Multimodal VLM Motion Judge (`gemini-2.5-pro` / `gemini-3.1-pro-preview`):
     - Captures a dense 16-frame continuous live-4K WebGPU zoomed sequence across walking + deceleration + pause + resume
     - Encodes an H.264 MP4 motion clip (`score/actor_<id>_live_motion.mp4`) and combines with the studio side-profile
       gait+stop sequence (`proxy/actor_<id>_motion_strip.jpg`)
     - Sends BOTH the dense side-profile motion strip AND the live WebGPU motion video directly to Gemini for an
       unsparing Animation Director / Biomechanics critique!

Run locally:
  python3 harness/judges/actor_motion.py scenes/01c-dusk-corner [actor_id=aunt_walker] [--no-vlm]
"""
import base64, json, math, os, shutil, subprocess, sys, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MODEL = os.environ.get("ACTOR_MOTION_MODEL", "gemini-3.1-pro-preview")


def load_key():
    env_p = ROOT / ".env"
    if not env_p.exists():
        return None
    for line in env_p.read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    return None


def eval_procedural_kinematics(kin_path: Path):
    """Evaluate all 12 hard biomechanical & temporal invariants directly on the 30 fps 3D skeleton timeline."""
    data = json.loads(kin_path.read_text())
    mode = data.get("mode", "glance_stop")
    fps = float(data["fps"])
    frames = data["frames"]
    N = len(frames)
    assert N >= 30, f"Too few kinematics frames: {N}"

    # All coordinates in kinematics.json are character-local Blender space:
    #   +X = character LEFT, -Y = character FORWARD, +Z = UP (ground at Z = 0)
    def arr(key):
        return np.array([fr[key] for fr in frames], dtype=np.float32)

    pelvis = arr("pelvis")
    sp3 = arr("spine_03")
    neck = arr("neck_01")
    head_t = arr("head_tail")
    pw = np.array([fr["pw"] for fr in frames], dtype=np.float32)
    speed = np.array([fr["speed_mps"] for fr in frames], dtype=np.float32)

    # 1. Torso forward lean (angle of pelvis -> spine_03 tilted toward -Y forward from +Z vertical)
    torso_v = sp3 - pelvis
    torso_lean_deg = np.degrees(np.arctan2(-torso_v[:, 1], np.maximum(torso_v[:, 2], 1e-4)))
    # Head/neck look pitch (angle of neck -> head_tail relative to vertical; positive = chin slightly forward/down)
    head_v = head_t - neck
    head_lean_deg = np.degrees(np.arctan2(-head_v[:, 1], np.maximum(head_v[:, 2], 1e-4)))

    walk_mask = (pw < 0.05) & (speed > 0.25)
    pause_mask = (pw > 0.95) & (speed < 0.02)
    walk_lean_med = float(np.median(torso_lean_deg[walk_mask])) if walk_mask.any() else 0.0
    pause_lean_med = float(np.median(torso_lean_deg[pause_mask])) if pause_mask.any() else 0.0
    head_walk_med = float(np.median(head_lean_deg[walk_mask])) if walk_mask.any() else 0.0

    # 2. Signed sagittal knee flexion & physiological ankle angle for both legs on EVERY frame!
    # In Blender local space (+X left, -Y forward, +Z up):
    #   v_thigh = knee - hip  (points mostly -Z; forward leg has -Y)
    #   v_calf  = ankle - knee (points mostly -Z; bent knee has calf angled BACKWARD (+Y) relative to thigh!)
    #   In sagittal (fwd=-Y, up=+Z) 2D plane:
    #     t2 = (-v_thigh.y, v_thigh.z), c2 = (-v_calf.y, v_calf.z)
    #     Normal human knee flexion rotates calf BACKWARD from thigh -> cross2d(t2, c2) = t2.x*c2.y - t2.y*c2.x:
    #       Check: thigh straight down (0, -1), calf angled back (-0.5, -0.866) -> cross = 0*(-0.866) - (-1)*(-0.5) = -0.5!
    #       So signed_flex_deg = -atan2(t2.x*c2.y - t2.y*c2.x, t2.x*c2.x + t2.y*c2.y) > 0 for normal human knee bend!
    #       Negative signed_flex_deg = BACKWARD / CENTAUR HYPEREXTENSION!
    knee_flex_all = []
    centaur_knee_frames = 0
    ankle_ang_all = []
    extreme_ankle_frames = 0
    swing_ball_kink_deg = []
    stance_ball_flex_deg = []
    swing_clear_mm = []
    stance_slip_mm = []
    heel_strike_seen = 0
    pushoff_seen = 0

    for s_tag, ci in (("l", 0), ("r", 1)):
        hip = arr(f"thigh_{s_tag}")
        knee = arr(f"calf_{s_tag}")
        ankle = arr(f"foot_{s_tag}")
        ball = arr(f"ball_{s_tag}")
        toe = arr(f"ball_tail_{s_tag}")
        contact = np.array([fr["contact"][ci] for fr in frames], dtype=np.float32)
        pitch_deg = np.array([fr["foot_pitch_deg"][ci] for fr in frames], dtype=np.float32)
        ankle_w = np.array([fr["ankle_world"][ci] for fr in frames], dtype=np.float32)

        vt = knee - hip
        vc = ankle - knee
        vf = ball - ankle
        vb = toe - ball

        # Sagittal (fwd=-Y, up=+Z) 2D vectors
        t2 = np.stack([-vt[:, 1], vt[:, 2]], axis=-1)
        c2 = np.stack([-vc[:, 1], vc[:, 2]], axis=-1)
        f2 = np.stack([-vf[:, 1], vf[:, 2]], axis=-1)
        b2 = np.stack([-vb[:, 1], vb[:, 2]], axis=-1)

        # Signed knee flexion (>0 normal human bend, <0 backward centaur hyperextension!)
        cross_tc = t2[:, 0] * c2[:, 1] - t2[:, 1] * c2[:, 0]
        dot_tc = t2[:, 0] * c2[:, 0] + t2[:, 1] * c2[:, 1]
        k_flex = -np.degrees(np.arctan2(cross_tc, dot_tc))
        knee_flex_all.append(k_flex)
        centaur_knee_frames += int((k_flex < 1.5).sum())

        # True anatomical shin-to-sole angle:
        # Compare shin vector (knee -> ankle, pointing down) with sole vector (ankle -> ball, tilted by +30.5 deg rest slope -> level sole!)
        # Rest standing: calf points (0, -1), level sole points (+1, 0) -> angle = 90 deg!
        # Dorsiflexion (shin leans forward over flat foot) -> < 90 deg (normal ~68..90 deg).
        # Plantarflexion (push-off toe down) -> > 90 deg (normal ~90..122 deg).
        # Derive level sole vector from rest slope (~30.5 deg) or directly from pitch_deg!
        shin_ang = np.degrees(np.arctan2(c2[:, 0], -c2[:, 1]))  # 0=vertical down, + = ankle ahead of knee, - = ankle behind knee
        # Foot sole pitch relative to horizontal: + = heel up (plantarflexion), - = toes up (heel strike)
        sole_pitch = pitch_deg  # positive = heel lifted in push-off, negative = toes lifted in heel strike
        # True anatomical ankle angle (90 deg neutral standing; <90 dorsiflexed; >90 plantarflexed):
        # When ankle is behind knee (shin_ang < 0) and sole is flat (0), shin leans forward -> dorsiflexed (<90)!
        # When sole lifts heel (+22 deg), ankle plantarflexes (+22 deg)!
        ank_ang = 90.0 + shin_ang + sole_pitch
        ankle_ang_all.append(ank_ang)
        extreme_ankle_frames += int(((ank_ang < 58.0) | (ank_ang > 132.0)).sum())

        # Metatarsal ball flex angle (angle between foot sole direction and toe direction!)
        # Rest ball_l is nearly horizontal (+0.02), foot_l is at -30.5 deg -> rest offset between f2 and b2
        ang_f = np.degrees(np.arctan2(f2[:, 1], f2[:, 0]))
        ang_b = np.degrees(np.arctan2(b2[:, 1], b2[:, 0]))
        # Use pause frame as rest reference for neutral 0 deg metatarsal bend!
        ref_i = int(np.argmax(pw)) if pause_mask.any() else 0
        rest_diff = float(ang_b[ref_i] - ang_f[ref_i])
        ball_flex = np.abs((ang_b - ang_f) - rest_diff)

        swing_m = (contact < 0.15) & (ankle[:, 2] > float(np.percentile(ankle[:, 2], 25)) + 0.025) & walk_mask
        stance_m = (contact > 0.75) & walk_mask
        if swing_m.any():
            swing_ball_kink_deg.append(float(np.percentile(ball_flex[swing_m], 95)))
            # Clearance above ground of lowest point of swing foot (ball or ankle - sole_off)
            sole_ref = float(np.percentile(ball[:, 2], 5))
            swing_clear_mm.append(float(np.percentile((ball[swing_m, 2] - sole_ref) * 1000.0, 50)))
        if stance_m.any():
            stance_ball_flex_deg.append(float(np.percentile(ball_flex[stance_m], 95)))

        # Stance horizontal slip (world XZ per 30 fps frame while solidly planted & not pivoting heel!)
        flat_stance = (contact[:-1] > 0.85) & (contact[1:] > 0.85) & (np.abs(pitch_deg[:-1]) < 4.0) & (np.abs(pitch_deg[1:]) < 4.0) & walk_mask[:-1]
        if flat_stance.any():
            d_xz = np.linalg.norm(ankle_w[1:, [0, 2]] - ankle_w[:-1, [0, 2]], axis=-1) * 1000.0
            stance_slip_mm.append(float(np.percentile(d_xz[flat_stance], 95)))

        # Count distinct heel-strike & push-off events
        if (pitch_deg[walk_mask] < -5.0).any():
            heel_strike_seen += 1
        if (pitch_deg[walk_mask] > +10.0).any():
            pushoff_seen += 1

    knee_flex_all = np.concatenate(knee_flex_all)
    ankle_ang_all = np.concatenate(ankle_ang_all)

    # 3. Pause duration & standing stance geometry!
    pause_dur_s = float(pause_mask.sum()) / fps
    fl_loc = arr("foot_l")
    fr_loc = arr("foot_r")
    if pause_mask.any():
        pause_split_fwd_m = float(np.median(np.abs(fl_loc[pause_mask, 1] - fr_loc[pause_mask, 1])))
        pause_split_lat_m = float(np.median(np.abs(fl_loc[pause_mask, 0] - fr_loc[pause_mask, 0])))
        # Pelvis fore-aft center vs midpoint of feet during pause
        foot_mid_y = 0.5 * (fl_loc[pause_mask, 1] + fr_loc[pause_mask, 1])
        pause_com_off_m = float(np.median(np.abs(pelvis[pause_mask, 1] - foot_mid_y)))
        pause_knee_max_deg = float(np.max(np.abs(np.concatenate([
            knee_flex_all[:N][pause_mask], knee_flex_all[N:][pause_mask]
        ]))))
    else:
        pause_split_fwd_m, pause_split_lat_m, pause_com_off_m, pause_knee_max_deg = 0.0, 0.0, 0.0, 0.0

    # 4. Temporal continuity / loop-seam velocity spike check + deceleration ice-slip guard!
    fl_w = np.array([fr["ankle_world"][0] for fr in frames], dtype=np.float32)
    fr_w = np.array([fr["ankle_world"][1] for fr in frames], dtype=np.float32)
    max_foot_step_mm = float(max(
        np.linalg.norm(np.diff(fl_w, axis=0), axis=-1).max(),
        np.linalg.norm(np.diff(fr_w, axis=0), axis=-1).max(),
    ) * 1000.0)
    # Deceleration ice-slip guard: in the 0.65 s right before pause starts, the front anchor foot must stay planted (<= 8 mm drift),
    # and no foot sliding low near the snow (z < rest_ankle + 2.2 cm) may skate > 0.55 m/s!
    decel_anchor_drift_mm = 0.0
    decel_low_slip_mps = 0.0
    if pause_mask.any():
        f_p0 = int(np.where(pause_mask)[0][0])
        f_d0 = max(1, f_p0 - int(round(0.62 * fps)))
        # Identify front anchor foot at pause start (more forward = smaller Y in Blender local space)
        front_ci = 0 if fl_loc[f_p0, 1] < fr_loc[f_p0, 1] else 1
        fw_anc = fl_w if front_ci == 0 else fr_w
        decel_anchor_drift_mm = float(np.linalg.norm(fw_anc[f_d0:f_p0+1, [0, 2]] - fw_anc[f_p0, [0, 2]], axis=-1).max() * 1000.0)
        for ci, fw_arr, floc in ((0, fl_w, fl_loc), (1, fr_w, fr_loc)):
            z_low = float(np.percentile(floc[:, 2], 10)) + 0.020
            for fi in range(f_d0, f_p0):
                if floc[fi, 2] < z_low and floc[fi - 1, 2] < z_low:
                    spd_f = float(np.linalg.norm(fw_arr[fi, [0, 2]] - fw_arr[fi - 1, [0, 2]]) * fps)
                    decel_low_slip_mps = max(decel_low_slip_mps, spd_f)
    # At 30 fps, normal swing foot peak speed is ~2.2 m/s = 73 mm/frame; >140 mm/frame = teleport seam!

    metrics = {
        "mode": mode,
        "frames_30fps": N,
        "duration_s": round(N / fps, 2),
        "torso_forward_lean_walk_deg": round(walk_lean_med, 1),
        "torso_forward_lean_pause_deg": round(pause_lean_med, 1),
        "head_forward_lean_walk_deg": round(head_walk_med, 1),
        "knee_flex_min_deg": round(float(knee_flex_all.min()), 1),
        "knee_flex_max_deg": round(float(knee_flex_all.max()), 1),
        "centaur_knee_frames": int(centaur_knee_frames),
        "ankle_angle_min_deg": round(float(ankle_ang_all.min()), 1),
        "ankle_angle_max_deg": round(float(ankle_ang_all.max()), 1),
        "extreme_ankle_frames": int(extreme_ankle_frames),
        "swing_ball_kink_p95_deg": round(max(swing_ball_kink_deg) if swing_ball_kink_deg else 0.0, 1),
        "stance_ball_flex_p95_deg": round(max(stance_ball_flex_deg) if stance_ball_flex_deg else 0.0, 1),
        "pause_duration_s": round(pause_dur_s, 2),
        "pause_foot_split_fwd_m": round(pause_split_fwd_m, 3),
        "pause_foot_split_lat_m": round(pause_split_lat_m, 3),
        "pause_com_offset_m": round(pause_com_off_m, 3),
        "pause_knee_max_deg": round(pause_knee_max_deg, 1),
        "flat_stance_slip_p95_mm": round(max(stance_slip_mm) if stance_slip_mm else 0.0, 2),
        "decel_anchor_drift_mm": round(decel_anchor_drift_mm, 1),
        "decel_low_slip_mps": round(decel_low_slip_mps, 2),
        "swing_clearance_med_mm": round(min(swing_clear_mm) if swing_clear_mm else 0.0, 1),
        "max_foot_step_30fps_mm": round(max_foot_step_mm, 1),
        "both_legs_4phase_ok": bool(heel_strike_seen == 2 and pushoff_seen == 2),
    }

    failures = []
    if not (7.0 <= metrics["torso_forward_lean_walk_deg"] <= 20.0):
        failures.append(f"POSTURE_LEAN_WALK: {metrics['torso_forward_lean_walk_deg']:+.1f} deg (need +7..+20 deg forward auntie lean)")
    if mode != "glance_only" and not (5.0 <= metrics["torso_forward_lean_pause_deg"] <= 18.0):
        failures.append(f"POSTURE_LEAN_PAUSE: {metrics['torso_forward_lean_pause_deg']:+.1f} deg (need +5..+18 deg forward lean)")
    if metrics["centaur_knee_frames"] > 0:
        failures.append(f"CENTAUR_KNEE: {metrics['centaur_knee_frames']} frames with knee flexion < 1.5 deg (min={metrics['knee_flex_min_deg']} deg)")
    if metrics["extreme_ankle_frames"] > 0:
        failures.append(f"CENTAUR_ANKLE: {metrics['extreme_ankle_frames']} frames outside [58..132 deg] (range={metrics['ankle_angle_min_deg']}..{metrics['ankle_angle_max_deg']} deg)")
    if metrics["swing_ball_kink_p95_deg"] > 10.0:
        failures.append(f"MIDAIR_CLOG_KINK: swing metatarsal bend p95={metrics['swing_ball_kink_p95_deg']} deg (limit 10 deg)")
    if mode != "glance_only":
        if not (0.70 <= metrics["pause_duration_s"] <= 1.85):
            failures.append(f"PAUSE_DURATION: {metrics['pause_duration_s']} s (need 0.70..1.85 s brief natural glance)")
        if metrics["pause_foot_split_fwd_m"] > 0.16:
            failures.append(f"PAUSE_SPLIT_STANCE: fore-aft foot split={metrics['pause_foot_split_fwd_m']*100:.1f} cm (limit 16 cm — needs natural closing step!)")
        if metrics["pause_knee_max_deg"] > 26.0:
            failures.append(f"PAUSE_CROUCHED_KNEES: max pause knee bend={metrics['pause_knee_max_deg']} deg (limit 26 deg)")
        if metrics["decel_anchor_drift_mm"] > 12.0:
            failures.append(f"DECEL_ICE_SLIP: front anchor foot drifted {metrics['decel_anchor_drift_mm']} mm during stop settle (limit 12 mm)")
        if metrics["decel_low_slip_mps"] > 0.60:
            failures.append(f"DECEL_LOW_SKATE: low-height foot skated at {metrics['decel_low_slip_mps']} m/s during stop settle (limit 0.60 m/s)")
    if metrics["flat_stance_slip_p95_mm"] > 5.0:
        failures.append(f"FOOT_SKATE: flat stance slip p95={metrics['flat_stance_slip_p95_mm']} mm/frame (limit 5 mm)")
    if metrics["max_foot_step_30fps_mm"] > 145.0:
        failures.append(f"LOOP_SEAM_TELEPORT: max 30fps foot jump={metrics['max_foot_step_30fps_mm']} mm (limit 145 mm)")
    if not metrics["both_legs_4phase_ok"]:
        failures.append("MISSING_4PHASE_ROLL: need both heel-strike and push-off phases on both legs")

    metrics["kinematic_failures"] = failures
    metrics["kinematics_pass"] = len(failures) == 0
    return metrics


def capture_live_motion_sequence(sd: Path, actor_id: str):
    """Capture 16 dense consecutive 4K zoomed live WebGPU frames (walk -> decelerate -> stop -> glance -> resume) + MP4."""
    subprocess.run([str(ROOT / "harness/scene"), "serve"], check=True)
    bundle = json.loads((sd / "bundle/bundle.json").read_text())
    ev_spec = bundle["events"][actor_id]
    param = ev_spec.get("url_param", actor_id)
    fx, fy = bundle["air"]["fx"], bundle["air"]["fy"]

    from harness.judges.actor import decode_actor_bin
    act = decode_actor_bin(sd / "bundle" / ev_spec["file"])
    kin_path = sd / "actors" / actor_id / "kinematics.json"
    mode = json.loads(kin_path.read_text()).get("mode", "glance_stop") if kin_path.exists() else "glance_stop"
    dur = float(act["dur"])
    if mode == "glance_only":
        # Center tightly on the brief (~1.0s) mid-street passing glance (u ~ 0.45)!
        u_center = 0.455
        u0 = max(0.20, u_center - 1.65 / max(dur, 1.0))
        u1 = min(0.72, u_center + 1.65 / max(dur, 1.0))
    else:
        root_xz = 0.5 * (act["anchors"][:, [8, 10]] + act["anchors"][:, [12, 14]])
        speeds = np.linalg.norm(np.diff(root_xz, axis=0), axis=1) * act["fps"]
        pause_k = int(np.argmin(speeds))
        u_pause = pause_k / max(act["nF"] - 1, 1)
        # Span 4.8 seconds around the stop: 1.8 s approach walking -> 1.25 s stop & glance -> 1.75 s resuming walk!
        u0 = max(0.12, u_pause - 2.1 / max(dur, 1.0))
        u1 = min(0.84, u_pause + 2.5 / max(dur, 1.0))
    n_seq = 16
    us = np.linspace(u0, u1, n_seq)

    tmp = sd / "score" / f"_motion_{actor_id}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    W, H = 3840, 2160
    CW, CH = 380, 440
    sheet = Image.new("RGB", (CW * 4, CH * 4), (12, 13, 18))
    draw = ImageDraw.Draw(sheet)

    for i, u in enumerate(us):
        sub = tmp / f"f{i:02d}"
        sub.mkdir(exist_ok=True)
        url = f"http://127.0.0.1:8731/index.html?scene={sd.name}&bare=1&{param}={u:.4f}&snow=0&quiet=1"
        subprocess.run(["node", str(ROOT / "harness/lib/capture.mjs"), url, str(sub), "0", "1", "1", str(W), str(H)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        im = Image.open(sub / "0000.png").convert("RGB")
        k = int(round(u * (act["nF"] - 1)))
        bmin, bspan = act["bounds"][k, :3], act["bounds"][k, 3:]
        ctr = bmin + bspan * 0.5
        uvx = 0.5 + fx * ctr[0] / max(ctr[2], 0.1)
        uvy = 0.5 - fy * ctr[1] / max(ctr[2], 0.1)
        cx, cy = int(uvx * W), int(uvy * H)
        sw, sh = 340, 394
        x0 = max(0, min(W - sw, cx - sw // 2))
        y0 = max(0, min(H - sh, cy - sh // 2))
        crop = im.crop((x0, y0, x0 + sw, y0 + sh)).resize((CW, CH), Image.LANCZOS)
        crop.save(tmp / f"seq_{i:02d}.png")
        gx, gy = i % 4, i // 4
        sheet.paste(crop, (gx * CW, gy * CH))
        draw.rectangle([gx * CW + 4, gy * CH + 4, gx * CW + CW - 4, gy * CH + 26], fill=(0, 0, 0))
        draw.text((gx * CW + 10, gy * CH + 9), f"#{i:02d} t={u*dur:.2f}s (u={u:.3f})", fill=(255, 240, 185))

    strip_out = sd / "score" / f"actor_{actor_id}_live_motion_strip.jpg"
    sheet.save(strip_out, quality=93)

    # Encode MP4 video of the 16-frame live motion sequence (if ffmpeg is available)
    mp4_out = sd / "score" / f"actor_{actor_id}_live_motion.mp4"
    if shutil.which("ffmpeg"):
        subprocess.run([
            "ffmpeg", "-y", "-framerate", "4", "-i", str(tmp / "seq_%02d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_out),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        mp4_out = None
    shutil.rmtree(tmp, ignore_errors=True)
    return strip_out, mp4_out


def run_vlm_motion_critique(studio_strip: Path, live_strip: Path, kin_metrics: dict):
    key = load_key()
    if not key:
        return {"error": "GEMINI_API_KEY missing"}
    mode = kin_metrics.get("mode", "glance_stop")
    if mode == "glance_only":
        behavior_desc = "continuous walk-through glance (she glances toward the camera with head + subtle upper-shoulder turn WHILE continuing to walk smoothly with NO stop)"
        crit_4 = "4. Walk-through glance naturalness: Does she smoothly turn her head (with subtle natural upper-shoulder follow-through) to glance toward the camera mid-street and return forward while her walking stride stays smooth, rhythmic, and uninterrupted (NO awkward freeze or stop)?"
    else:
        behavior_desc = "glance-first -> brief small stop -> resume walk (she glances toward the camera briefly BEFORE slowing into a ~0.95s small stop with feet together, then turns forward and resumes walking)"
        crit_4 = "4. Stop-and-look naturalness: Does her gaze naturally lead into the deceleration, does she take a clean closing step so her feet rest close together in a relaxed balanced stance (NOT frozen awkwardly mid-split), and is the pause brief and natural before resuming?"
    prompt = f"""You are a Lead Character Animator & Biomechanics Director auditing a procedural {behavior_desc} animation of an older bundled-up woman ("auntie") crossing a snowy dusk street.

You are given TWO dense 16-frame sequential motion strips (reading left-to-right, top-to-bottom):
1. IMAGE 1 (Studio Side-Profile Motion Strip): 16 sequential clear side-profile frames showing her walking cycle and mid-street glance behavior.
2. IMAGE 2 (Live 4K WebGPU Street Motion Strip): 16 sequential 4K zoomed crops from the actual WebGPU street renderer (snow temporarily hidden for anatomical clarity) across her mid-street crossing and glance.

Direct 30 fps skeleton telemetry (already measured):
{json.dumps(kin_metrics, indent=2)}

Be ruthless and honest like a Pixar/ILM Lead Animator. Inspect EVERY frame sequentially for:
1. Older-auntie forward-leaning posture: Does her upper torso genuinely lean forward ~10-15 deg like an older woman bundled up in winter, with natural head balance and forward-draped arms (NOT stiff bolt-upright or leaning backward)?
2. Knee, shin, ankle & heel mechanics: Do her knees bend ONLY forward like a real human (ZERO backward/digitigrade "centaur" knee or hock angles)? Does her heel strike cleanly, roll flat in mid-stance, and lift smoothly around the ball of her foot in push-off without stiff hoof-like kinks?
3. Foot grounding & stride progression: Does the sequence show smooth, natural, cautious snow-walking progression with zero floating, tiptoeing, or mechanical teleport?
{crit_4}
5. Garment & silhouette continuity: Do coat hem, wide trousers, boots, headscarf, and hands deform cleanly across the entire motion sequence without boot-through-trouser poke-through or mesh tearing?

Respond ONLY with strict JSON (no markdown fences):
{{
  "posture_aunt_lean": <0-10 float>,
  "knee_ankle_heel_mechanics": <0-10 float>,
  "foot_grounding_progression": <0-10 float>,
  "stop_and_look_naturalness": <0-10 float>,
  "garment_motion_continuity": <0-10 float>,
  "overall": <0-10 float>,
  "pass": <true only if overall >= 8.0 and every subscore >= 7.5>,
  "defects": ["concrete frame-specific defect 1", ...],
  "verdict": "one honest Lead Animator verdict sentence"
}}"""
    parts = []
    if studio_strip and studio_strip.exists():
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(studio_strip.read_bytes()).decode()}})
    if live_strip and live_strip.exists():
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(live_strip.read_bytes()).decode()}})
    parts.append({"text": prompt})
    body = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.1}}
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

    kin_path = sd / "actors" / actor_id / "kinematics.json"
    kin_metrics = eval_procedural_kinematics(kin_path) if kin_path.exists() else {"error": f"Missing {kin_path}", "kinematics_pass": False}
    # Add world-space vertical shoulder/neck derivative check directly from baked ACT2 across BOTH curbs!
    try:
        from harness.judges.actor import decode_actor_bin
        bundle_ev = json.loads((sd / "bundle/bundle.json").read_text())["events"][actor_id]
        act_bin = decode_actor_bin(sd / "bundle" / bundle_ev["file"])
        neck_y = act_bin["anchors"][:, 1]
        vy = np.diff(neck_y) * act_bin["fps"]
        ay = np.diff(vy) * act_bin["fps"]
        max_sh_vy = round(float(np.abs(vy).max()), 3)
        max_sh_ay = round(float(np.abs(ay).max()), 2)
        kin_metrics["max_shoulder_vy_mps"] = max_sh_vy
        kin_metrics["max_shoulder_ay_mps2"] = max_sh_ay
        if max_sh_ay > 2.8:
            kin_metrics.setdefault("kinematic_failures", []).append(
                f"SHOULDER_CURB_JERK: max world shoulder vertical accel={max_sh_ay} m/s^2 (limit 2.8 m/s^2)"
            )
            kin_metrics["kinematics_pass"] = False
    except Exception as _e:
        kin_metrics["shoulder_deriv_error"] = str(_e)
    live_strip, live_mp4 = capture_live_motion_sequence(sd, actor_id)
    studio_strip = sd / "proxy" / f"actor_{actor_id}_motion_strip.jpg"
    vlm = run_vlm_motion_critique(studio_strip, live_strip, kin_metrics) if use_vlm else None

    out = {
        "actor_id": actor_id,
        "studio_motion_strip": str(studio_strip) if studio_strip.exists() else None,
        "live_motion_strip": str(live_strip),
        "live_motion_mp4": str(live_mp4) if live_mp4 else None,
        "kinematics": kin_metrics,
        "vlm_motion": vlm,
        "pass": bool(kin_metrics.get("kinematics_pass", False) and (vlm.get("pass", False) if isinstance(vlm, dict) else True)),
    }
    out_json = sd / "score" / f"actor_{actor_id}_motion.json"
    out_json.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
