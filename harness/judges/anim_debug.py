#!/usr/bin/env python3
"""Cross-stage animation debugger: high-dimensional visual trails + n-th order analytical derivatives.

Compares Stage 1 (original video), Stage 2 (raw mocap/Cartwheel BVH), and Stage 4 (final baked
kinematics.json + ACT2 vertex buffer + live WebGPU frames) to pinpoint exactly where errors
accumulate (stalls, backward reversals, waddle, jerk explosions, curb high-kicks, and rigid
mesh/coat protrusions like knee spikes).

Usage:
  python3 harness/judges/anim_debug.py --scene scenes/01c-dusk-corner --actor aunt_walker_seedance_8688 \
      --bvh scratch/aunt_candidates/comic4/seedance_close_8688_24fps.bvh \
      --source-video scratch/aunt_candidates/01_seedance_close.mp4 \
      --c4-preview scratch/aunt_candidates/comic4/seedance_close_8688_preview.mp4 \
      --live-frames scratch/aunt_ai_alts/live_frames_8688 \
      --out-dir scratch/aunt_ai_alts/debug_before
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "harness/stages/aunt_comic4_astra"))
try:
    from capture import gauss, read_bvh
    import comic_motion
except Exception:
    gauss = None
    read_bvh = None
    comic_motion = None


def _gauss_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 1e-4 or len(arr) < 3:
        return arr.copy()
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    if arr.ndim == 1:
        p = np.pad(arr, r, mode="edge")
        return np.convolve(p, k, mode="valid")
    out = np.empty_like(arr, dtype=np.float64)
    for c in range(arr.shape[1]):
        p = np.pad(arr[:, c], r, mode="edge")
        out[:, c] = np.convolve(p, k, mode="valid")
    return out


def _derivatives(pos: np.ndarray, dt: float) -> dict[str, Any]:
    v = np.gradient(pos, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    j = np.gradient(a, dt, axis=0)
    mag = (lambda x: np.abs(x)) if pos.ndim == 1 else (lambda x: np.linalg.norm(x, axis=-1))
    vm, am, jm = mag(v), mag(a), mag(j)
    if pos.ndim == 1:
        revs = int(np.sum((v[:-1] * v[1:]) < 0))
    else:
        mask = (vm[:-1] > 0.05) & (vm[1:] > 0.05)
        cos = np.sum(v[:-1] * v[1:], axis=-1) / np.maximum(vm[:-1] * vm[1:], 1e-9)
        revs = int(np.sum(mask & (cos < -0.2)))
    return {
        "v": v, "a": a, "j": j,
        "vm": vm, "am": am, "jm": jm,
        "v_med": float(np.median(vm)),
        "v_p95": float(np.percentile(vm, 95)),
        "a_p95": float(np.percentile(am, 95)),
        "a_max": float(np.max(am)),
        "j_p95": float(np.percentile(jm, 95)),
        "j_max": float(np.max(jm)),
        "revs": revs,
    }


def load_act2_mesh(bin_path: Path) -> dict[str, Any]:
    """Decode ACT2 binary actor mesh into (N_frames, N_verts, 3) world positions."""
    raw = bin_path.read_bytes()
    magic, n_verts, n_tris, n_frames, fps, duration, flags, _ = struct.unpack_from("<4sIIIffII", raw, 0)
    assert magic == b"ACT2", f"Unexpected magic {magic!r}"
    off = 32
    tris = np.frombuffer(raw, dtype="<u4", count=n_tris * 3, offset=off).reshape(n_tris, 3)
    off += n_tris * 3 * 4
    stat = np.frombuffer(raw, dtype="<u4", count=n_verts * 3, offset=off).reshape(n_verts, 3)
    off += n_verts * 3 * 4
    bounds = np.frombuffer(raw, dtype="<f4", count=n_frames * 6, offset=off).reshape(n_frames, 6)
    off += n_frames * 6 * 4
    anchors = np.frombuffer(raw, dtype="<f4", count=n_frames * 16, offset=off).reshape(n_frames, 16)
    off += n_frames * 16 * 4
    frames_u32 = np.frombuffer(raw, dtype="<u4", count=n_frames * n_verts * 2, offset=off).reshape(n_frames, n_verts, 2)
    return {
        "n_verts": int(n_verts),
        "n_tris": int(n_tris),
        "n_frames": int(n_frames),
        "fps": float(fps),
        "duration": float(duration),
        "tris": tris,
        "bounds": bounds,
        "anchors": anchors,
        "frames_u32": frames_u32,
    }


def decode_act2_frame(act2: dict[str, Any], f: int) -> np.ndarray:
    lo = act2["frames_u32"][f, :, 0]
    hi = act2["frames_u32"][f, :, 1]
    q = np.column_stack([lo & 65535, lo >> 16, hi & 65535]).astype(np.float32) / 65535.0
    b = act2["bounds"][f]
    return q * b[3:] + b[:3]


def analyze_act2_protrusion(act2: dict[str, Any], kin_frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure maximum forward mesh protrusion in the lower-coat/knee band relative to the pelvis & knees."""
    n = min(act2["n_frames"], len(kin_frames))
    # Sample every 2nd frame for speed (still catches every stride peak)
    idxs = list(range(0, n, 2))
    fwd_ahead_pelvis = np.zeros(len(idxs), dtype=np.float64)
    fwd_ahead_knee = np.zeros(len(idxs), dtype=np.float64)
    coat_span_y = np.zeros(len(idxs), dtype=np.float64)
    # Also compute vertex-level temporal jerk in the lower-coat band (y_rel in 0.42..0.72)
    prev_p = None
    prev_v = None
    prev_a = None
    band_verts = None
    mesh_jerks = []

    for k, f in enumerate(idxs):
        kf = kin_frames[f]
        root = np.asarray(kf["root"][:3], dtype=np.float64)
        yaw = float(kf["root"][3])
        fw = np.array([math.sin(yaw), 0.0, math.cos(yaw)], dtype=np.float64)
        pts = decode_act2_frame(act2, f).astype(np.float64)
        rel = pts - root[None, :]
        h = rel[:, 1]
        # Knee-to-hem coat zone (0.43 m .. 0.72 m above ground)
        mask = (h >= 0.43) & (h <= 0.72)
        if band_verts is None:
            band_verts = np.where(mask)[0][::4]
        if np.any(mask):
            proj_fwd = rel[mask] @ fw
            fwd_ahead_pelvis[k] = float(np.percentile(proj_fwd, 99.5))
            coat_span_y[k] = float(np.percentile(proj_fwd, 99.5) - np.percentile(proj_fwd, 0.5))
            # Compare against actual frontmost knee bone (calf_l / calf_r head in local Blender coords:
            # Blender -Y is forward, +X is left, +Z is up -> actor fwd = -y_bl)
            kl = kf.get("calf_l", [0, 0, 0.47])
            kr = kf.get("calf_r", [0, 0, 0.47])
            knee_fwd_max = max(-float(kl[1]), -float(kr[1]))
            fwd_ahead_knee[k] = fwd_ahead_pelvis[k] - knee_fwd_max
        # Local frame coords for temporal jerk on coat band
        if band_verts is not None and len(band_verts) > 0:
            c, s = math.cos(-yaw), math.sin(-yaw)
            loc = np.column_stack([
                rel[band_verts, 0] * c + rel[band_verts, 2] * s,
                rel[band_verts, 1],
                -rel[band_verts, 0] * s + rel[band_verts, 2] * c,
            ])
            dt = 2.0 / act2["fps"]
            if prev_p is not None:
                v = (loc - prev_p) / dt
                if prev_v is not None:
                    a = (v - prev_v) / dt
                    if prev_a is not None:
                        j = np.linalg.norm((a - prev_a) / dt, axis=-1)
                        mesh_jerks.append(float(np.percentile(j, 95)))
                    prev_a = a
                prev_v = v
            prev_p = loc

    full_protrusion = np.interp(np.arange(n), idxs, fwd_ahead_knee)
    full_pelvis_fwd = np.interp(np.arange(n), idxs, fwd_ahead_pelvis)
    return {
        "fwd_ahead_knee_m": full_protrusion,
        "fwd_ahead_pelvis_m": full_pelvis_fwd,
        "max_ahead_knee_cm": float(np.max(full_protrusion) * 100.0),
        "p95_ahead_knee_cm": float(np.percentile(full_protrusion, 95) * 100.0),
        "max_ahead_pelvis_cm": float(np.max(full_pelvis_fwd) * 100.0),
        "coat_span_max_cm": float(np.max(coat_span_y) * 100.0),
        "coat_local_jerk_p95": float(np.percentile(mesh_jerks, 95)) if mesh_jerks else 0.0,
    }


def analyze_bvh_stage2(bvh_path: Path) -> dict[str, Any] | None:
    if read_bvh is None or not bvh_path.exists():
        return None
    names, p, dt, _ = read_bvh(bvh_path, rotations=True)
    p = p[1:]
    j = names.index
    hips = p[:, j("Hips")]
    xy = hips[:, [0, 2]]
    track = _gauss_1d(xy, 16.0)
    F = np.gradient(track, axis=0)
    F /= np.maximum(np.linalg.norm(F, axis=-1, keepdims=True), 1e-9)
    L = F[:, ::-1] * np.array([1.0, -1.0])
    progress = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(track, axis=0), axis=1))]

    def proj(x):
        return np.column_stack([
            np.sum((x[:, [0, 2]] - track) * L, axis=1),
            x[:, 1],
            progress + np.sum((x[:, [0, 2]] - track) * F, axis=1),
        ])

    h = proj(hips)
    fl = proj(p[:, j("LeftFoot")])
    fr = proj(p[:, j("RightFoot")])
    vfwd = np.gradient(h[:, 2], dt)
    vlat = np.gradient(h[:, 0], dt)
    dh = _derivatives(h, dt)
    dfl = _derivatives(fl, dt)
    dfr = _derivatives(fr, dt)
    return {
        "n_frames": int(len(h)),
        "duration_s": float(len(h) * dt),
        "dist_m": float(h[-1, 2] - h[0, 2]),
        "vfwd": vfwd,
        "vlat": vlat,
        "lat_m": h[:, 0],
        "fl_y": fl[:, 1] - float(np.percentile(fl[:, 1], 10)),
        "fr_y": fr[:, 1] - float(np.percentile(fr[:, 1], 10)),
        "v_fwd_med": float(np.median(vfwd)),
        "v_fwd_min": float(np.min(vfwd)),
        "stall_frames": int(np.sum(vfwd < 0.25)),
        "backward_frames": int(np.sum(vfwd < -0.02)),
        "lat_sway_p95_cm": float(np.ptp(np.percentile(h[:, 0], [5, 95])) * 100.0),
        "v_lat_p95": float(np.percentile(np.abs(vlat), 95)),
        "waddle_ratio": float(np.percentile(np.abs(vlat), 95) / max(float(np.median(vfwd)), 0.05)),
        "hips_a_p95": dh["a_p95"],
        "hips_j_p95": dh["j_p95"],
        "hips_j_max": dh["j_max"],
        "foot_j_p95": max(dfl["j_p95"], dfr["j_p95"]),
        "foot_j_max": max(dfl["j_max"], dfr["j_max"]),
        "hips_am": dh["am"],
        "hips_jm": dh["jm"],
        "foot_jm": np.maximum(dfl["jm"], dfr["jm"]),
    }


def analyze_stage4(scene_dir: Path, actor_id: str, actor_dir_override: Path | None = None) -> dict[str, Any]:
    actor_dir = actor_dir_override if actor_dir_override else (scene_dir / "actors" / actor_id)
    kin_path = actor_dir / "kinematics.json"
    kin = json.loads(kin_path.read_text())
    frames = kin["frames"]
    fps = float(kin.get("fps", 24))
    dt = 1.0 / fps
    n = len(frames)

    root = np.asarray([f["root"][:3] for f in frames], dtype=np.float64)
    yaw = np.asarray([f["root"][3] for f in frames], dtype=np.float64)
    fl_w = np.asarray([f["ankle_world"][0] for f in frames], dtype=np.float64)
    fr_w = np.asarray([f["ankle_world"][1] for f in frames], dtype=np.float64)
    sup = np.asarray([f.get("support", f.get("contact", [0, 0])) for f in frames], dtype=np.float64)

    # Terrain function from model.json (matches 01c-dusk-corner)
    m_path = scene_dir / "proxy/model/model.json"
    if m_path.exists():
        M = json.loads(m_path.read_text())
        up_g = np.array(M["frame"]["up"], dtype=np.float64)
        g0 = float(M["frame"]["ground_m"])

        def terrain_y(xs, zs):
            base = (g0 - xs * up_g[0] - zs * up_g[2]) / up_g[1]
            xl = 4.04 + 0.280 * (zs - 30.0)
            xr = 7.85 + 0.328 * (zs - 27.3)
            tl = np.clip((xs - (xl - 0.06)) / 0.14, 0.0, 1.0)
            tr = np.clip((xs - (xr - 0.06)) / 0.14, 0.0, 1.0)
            return base + 0.125 * (1.0 - tl * tl * (3.0 - 2.0 * tl)) + 0.115 * (tr * tr * (3.0 - 2.0 * tr))
    else:
        def terrain_y(xs, zs):
            return np.zeros_like(xs)

    # Use local stride-window centerline (sigma=10 frames ~0.42s) to separate genuine stride-phase
    # lateral pelvis sway from the street's own global right-turn curve onto the far pavement!
    track_xz = _gauss_1d(root[:, [0, 2]], 10.0)
    F = np.gradient(track_xz, axis=0)
    F /= np.maximum(np.linalg.norm(F, axis=-1, keepdims=True), 1e-9)
    L = F[:, ::-1] * np.array([1.0, -1.0])
    s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(track_xz, axis=0), axis=1))]

    droot = np.gradient(root, dt, axis=0)
    vfwd = np.sum(droot[:, [0, 2]] * F, axis=1)
    vlat = np.sum(droot[:, [0, 2]] * L, axis=1)
    lat_m = np.sum((root[:, [0, 2]] - track_xz) * L, axis=1)

    dh = _derivatives(root, dt)
    dfl = _derivatives(fl_w, dt)
    dfr = _derivatives(fr_w, dt)

    fl_lift = fl_w[:, 1] - terrain_y(fl_w[:, 0], fl_w[:, 2]) - 0.092
    fr_lift = fr_w[:, 1] - terrain_y(fr_w[:, 0], fr_w[:, 2]) - 0.092

    # Stance slip
    slips = []
    for si, fw_arr in enumerate((fl_w, fr_w)):
        st = sup[:, si] > 0.5
        for i in range(1, n):
            if st[i] and st[i - 1]:
                slips.append(float(np.linalg.norm(fw_arr[i, [0, 2]] - fw_arr[i - 1, [0, 2]]) * 1000.0))

    # ACT2 mesh protrusion check
    bin_path = actor_dir / f"actor_{actor_id}.bin"
    if not bin_path.exists():
        bin_path = scene_dir / "bundle" / f"actor_{actor_id}.bin"
    act2_metrics = None
    if bin_path.exists():
        act2 = load_act2_mesh(bin_path)
        act2_metrics = analyze_act2_protrusion(act2, frames)

    # Anomaly frame masks
    stall_mask = vfwd < 0.25
    back_mask = vfwd < -0.02
    high_kick_mask = (fl_lift > 0.21) | (fr_lift > 0.21)
    jerk_mask = (dh["jm"] > 60.0) | (np.maximum(dfl["jm"], dfr["jm"]) > 220.0)
    waddle_mask = np.abs(lat_m) > 0.045

    # Measure stance knee flexion (catches Groucho-squat / collapsed pelvis!)
    def _knee_deg(h, k, a):
        v1 = np.asarray(h, np.float64) - np.asarray(k, np.float64)
        v2 = np.asarray(a, np.float64) - np.asarray(k, np.float64)
        c = float(np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9))
        return 180.0 - math.degrees(math.acos(max(-1.0, min(1.0, c))))

    st_knees = []
    hip_heights = []
    for f_obj in frames:
        if "thigh_l" in f_obj and "calf_l" in f_obj and "foot_l" in f_obj:
            hip_heights.append(0.5 * (float(f_obj["thigh_l"][2]) + float(f_obj["thigh_r"][2])))
            s_arr = f_obj.get("support", f_obj.get("contact", [0, 0]))
            if s_arr[0] > 0.5:
                st_knees.append(_knee_deg(f_obj["thigh_l"], f_obj["calf_l"], f_obj["foot_l"]))
            if s_arr[1] > 0.5:
                st_knees.append(_knee_deg(f_obj["thigh_r"], f_obj["calf_r"], f_obj["foot_r"]))
    stance_knee_med_deg = float(np.median(st_knees)) if st_knees else 0.0
    hip_z_med_m = float(np.median(hip_heights)) if hip_heights else 0.837

    res = {
        "actor_id": actor_id,
        "n_frames": n,
        "fps": fps,
        "duration_s": float((n - 1) * dt),
        "dist_m": float(s_arc[-1]),
        "avg_speed_mps": float(s_arc[-1] / max((n - 1) * dt, 1e-6)),
        "v_fwd_med": float(np.median(vfwd)),
        "v_fwd_min": float(np.min(vfwd)),
        "v_fwd_max": float(np.max(vfwd)),
        "stall_frames": int(np.sum(stall_mask)),
        "backward_frames": int(np.sum(back_mask)),
        "lat_sway_p95_cm": float(np.ptp(np.percentile(lat_m, [5, 95])) * 100.0),
        "lat_sway_max_cm": float(np.max(np.abs(lat_m)) * 100.0),
        "v_lat_p95": float(np.percentile(np.abs(vlat), 95)),
        "waddle_ratio": float(np.percentile(np.abs(vlat), 95) / max(float(np.median(vfwd)), 0.05)),
        "hips_a_p95": dh["a_p95"],
        "hips_j_p95": dh["j_p95"],
        "hips_j_max": dh["j_max"],
        "hips_revs": dh["revs"],
        "foot_a_p95": max(dfl["a_p95"], dfr["a_p95"]),
        "foot_j_p95": max(dfl["j_p95"], dfr["j_p95"]),
        "foot_j_max": max(dfl["j_max"], dfr["j_max"]),
        "foot_revs": dfl["revs"] + dfr["revs"],
        "max_foot_lift_l_cm": float(np.max(fl_lift) * 100.0),
        "max_foot_lift_r_cm": float(np.max(fr_lift) * 100.0),
        "stance_slip_p95_mm": float(np.percentile(slips, 95)) if slips else 0.0,
        "stance_knee_med_deg": stance_knee_med_deg,
        "hip_z_med_m": hip_z_med_m,
        "coat_protrusion_max_cm": act2_metrics["max_ahead_knee_cm"] if act2_metrics else None,
        "coat_protrusion_p95_cm": act2_metrics["p95_ahead_knee_cm"] if act2_metrics else None,
        "coat_local_jerk_p95": act2_metrics["coat_local_jerk_p95"] if act2_metrics else None,
        # Arrays for plotting (stripped before JSON dump)
        "_arrays": {
            "s_arc": s_arc,
            "vfwd": vfwd,
            "vlat": vlat,
            "lat_m": lat_m,
            "fl_lift": fl_lift,
            "fr_lift": fr_lift,
            "terrain_y": terrain_y(root[:, 0], root[:, 2]),
            "hips_am": dh["am"],
            "hips_jm": dh["jm"],
            "foot_am": np.maximum(dfl["am"], dfr["am"]),
            "foot_jm": np.maximum(dfl["jm"], dfr["jm"]),
            "coat_protrusion_m": act2_metrics["fwd_ahead_knee_m"] if act2_metrics else np.zeros(n),
            "stall_mask": stall_mask,
            "back_mask": back_mask,
            "high_kick_mask": high_kick_mask,
            "jerk_mask": jerk_mask,
            "waddle_mask": waddle_mask,
            "frames": frames,
            "root": root,
            "yaw": yaw,
            "fl_w": fl_w,
            "fr_w": fr_w,
        },
    }
    # Evaluate strict biomechanical gates
    gates = {
        "pace_natural": (0.62 <= res["avg_speed_mps"] <= 1.05, f"{res['avg_speed_mps']:.2f} m/s (target 0.62..1.05)"),
        "no_backward_reversals": (res["backward_frames"] == 0, f"{res['backward_frames']}f (target 0)"),
        "no_stalls": (res["stall_frames"] == 0, f"{res['stall_frames']}f <0.25m/s (min={res['v_fwd_min']:+.2f})"),
        "no_penguin_waddle": (res["lat_sway_p95_cm"] <= 7.5 and res["waddle_ratio"] <= 0.30,
                              f"sway={res['lat_sway_p95_cm']:.1f}cm ratio={res['waddle_ratio']:.2f} (<=7.5cm, <=0.30)"),
        "smooth_hips_jerk": (res["hips_j_p95"] <= 45.0, f"j95={res['hips_j_p95']:.1f} m/s^3 (<=45)"),
        "smooth_foot_jerk": (res["foot_j_p95"] <= 140.0 and res["foot_j_max"] <= 400.0,
                             f"j95={res['foot_j_p95']:.1f} max={res['foot_j_max']:.0f} m/s^3"),
        "natural_curb_lift": (max(res["max_foot_lift_l_cm"], res["max_foot_lift_r_cm"]) <= 21.5,
                              f"L={res['max_foot_lift_l_cm']:.1f}cm R={res['max_foot_lift_r_cm']:.1f}cm (<=21.5cm)"),
        "upright_stance_posture": (stance_knee_med_deg <= 32.0 and hip_z_med_m >= 0.775,
                                   f"knee={stance_knee_med_deg:.1f}deg hip_z={hip_z_med_m:.3f}m (<=32deg, >=0.775m)"),
        "no_coat_knee_beak": ((res["coat_protrusion_max_cm"] or 0.0) <= 16.5,
                              f"max={res['coat_protrusion_max_cm']:.1f}cm p95={res['coat_protrusion_p95_cm']:.1f}cm (<=16.5cm)"
                              if res["coat_protrusion_max_cm"] is not None else "n/a"),
    }
    res["gates"] = {k: {"pass": bool(ok), "detail": msg} for k, (ok, msg) in gates.items()}
    res["passed"] = sum(1 for ok, _ in gates.values() if ok)
    res["total_gates"] = len(gates)
    return res


def draw_derivatives_dashboard(stage4: dict[str, Any], stage2: dict[str, Any] | None, out_path: Path) -> None:
    W, H = 1600, 1180
    img = Image.new("RGB", (W, H), (16, 18, 24))
    dr = ImageDraw.Draw(img)
    arr = stage4["_arrays"]
    n = stage4["n_frames"]
    u4 = np.linspace(0.0, 1.0, n)

    title = (f"ANIMATION DERIVATIVES DASHBOARD | {stage4['actor_id']} | "
             f"{stage4['duration_s']:.2f}s ({stage4['avg_speed_mps']:.2f} m/s) | "
             f"GATES: {stage4['passed']}/{stage4['total_gates']}")
    dr.text((24, 12), title, fill=(235, 240, 250))

    # Gate badges strip
    gx = 24
    for gname, g in stage4["gates"].items():
        col = (46, 170, 95) if g["pass"] else (225, 65, 65)
        lbl = f"{'PASS' if g['pass'] else 'FAIL'} {gname}: {g['detail']}"
        tw = len(lbl) * 6 + 14
        if gx + tw > W - 20:
            break
        dr.rectangle([gx, 34, gx + tw, 52], fill=col)
        dr.text((gx + 6, 37), lbl, fill=(255, 255, 255))
        gx += tw + 8

    rows = [
        ("d0: Foot Lift (cyan=L, mag=R) & Coat Knee Protrusion (orange, red>16.5cm) [cm]", -2.0, 32.0),
        ("d1: Forward Speed v_fwd (green, red<0.25 / <0) & |v_lat| (purple) [m/s]  (dashed=Raw Comic4)", -0.5, 1.35),
        ("d0: Lateral Pelvis Sway (purple, green band=+-3.5cm) [cm]  (dashed=Raw Comic4)", -12.0, 12.0),
        ("d2: Acceleration |a| (gold=Pelvis, cyan=Foot max) [m/s^2]", 0.0, 18.0),
        ("d3: Jerk |d3p/dt3| (gold=Pelvis, cyan=Foot max, red spikes>220) [m/s^3]", 0.0, 360.0),
    ]

    pad_l, pad_r, top_y = 64, 24, 66
    row_h = 205
    gap = 16

    def to_xy(u_arr, y_arr, y0, y1, rtop, rh):
        xs = pad_l + u_arr * (W - pad_l - pad_r)
        yn = np.clip((y_arr - y0) / max(y1 - y0, 1e-6), 0.0, 1.0)
        ys = rtop + rh - yn * rh
        return list(zip(xs.tolist(), ys.tolist()))

    for ri, (rtitle, y0, y1) in enumerate(rows):
        rt = top_y + ri * (row_h + gap)
        dr.rectangle([pad_l, rt, W - pad_r, rt + row_h], fill=(24, 27, 36), outline=(55, 62, 78))
        dr.text((pad_l + 8, rt + 4), rtitle, fill=(215, 222, 238))
        # Horizontal grid
        for frac in (0.25, 0.5, 0.75):
            yy = int(rt + row_h * (1.0 - frac))
            dr.line([(pad_l, yy), (W - pad_r, yy)], fill=(38, 42, 54))
            val = y0 + frac * (y1 - y0)
            dr.text((8, yy - 6), f"{val:5.1f}", fill=(140, 150, 170))

        if ri == 0:
            # Threshold line 21.5 cm foot lift, 16.5 cm coat protrusion
            for thr, col in [(21.5, (180, 60, 100)), (16.5, (210, 120, 45))]:
                yy = int(rt + row_h * (1.0 - (thr - y0) / (y1 - y0)))
                dr.line([(pad_l, yy), (W - pad_r, yy)], fill=col)
            dr.line(to_xy(u4, arr["fl_lift"] * 100.0, y0, y1, rt, row_h), fill=(70, 215, 255), width=2)
            dr.line(to_xy(u4, arr["fr_lift"] * 100.0, y0, y1, rt, row_h), fill=(255, 105, 225), width=2)
            cp = arr["coat_protrusion_m"] * 100.0
            dr.line(to_xy(u4, cp, y0, y1, rt, row_h), fill=(255, 165, 50), width=3)
            # Mark high kicks & coat beak spikes in bright red
            for f in np.where(arr["high_kick_mask"] | (cp > 16.5))[0][::2]:
                xx = int(pad_l + u4[f] * (W - pad_l - pad_r))
                yv = max(arr["fl_lift"][f] * 100.0, arr["fr_lift"][f] * 100.0, cp[f])
                yy = int(rt + row_h * (1.0 - np.clip((yv - y0) / (y1 - y0), 0, 1)))
                dr.ellipse([xx - 4, yy - 4, xx + 4, yy + 4], fill=(255, 45, 45))

        elif ri == 1:
            # Zero and 0.25 m/s stall line
            for thr, col in [(0.0, (220, 60, 60)), (0.25, (180, 110, 50)), (0.75, (60, 120, 80))]:
                yy = int(rt + row_h * (1.0 - (thr - y0) / (y1 - y0)))
                dr.line([(pad_l, yy), (W - pad_r, yy)], fill=col)
            if stage2 is not None:
                u2 = np.linspace(0.0, 1.0, stage2["n_frames"])
                pts2 = to_xy(u2, stage2["vfwd"], y0, y1, rt, row_h)
                for i in range(0, len(pts2) - 2, 3):
                    dr.line([pts2[i], pts2[i + 1]], fill=(100, 155, 115), width=1)
            dr.line(to_xy(u4, np.abs(arr["vlat"]), y0, y1, rt, row_h), fill=(185, 120, 255), width=2)
            dr.line(to_xy(u4, arr["vfwd"], y0, y1, rt, row_h), fill=(80, 235, 130), width=2)
            for f in np.where(arr["stall_mask"] | arr["back_mask"])[0]:
                xx = int(pad_l + u4[f] * (W - pad_l - pad_r))
                yy = int(rt + row_h * (1.0 - np.clip((arr["vfwd"][f] - y0) / (y1 - y0), 0, 1)))
                col = (255, 30, 30) if arr["back_mask"][f] else (255, 130, 40)
                dr.ellipse([xx - 3, yy - 3, xx + 3, yy + 3], fill=col)

        elif ri == 2:
            # Green physiological sway band +-3.5cm
            ya = int(rt + row_h * (1.0 - (3.5 - y0) / (y1 - y0)))
            yb = int(rt + row_h * (1.0 - (-3.5 - y0) / (y1 - y0)))
            dr.rectangle([pad_l + 1, ya, W - pad_r - 1, yb], fill=(24, 42, 34))
            if stage2 is not None:
                u2 = np.linspace(0.0, 1.0, stage2["n_frames"])
                pts2 = to_xy(u2, stage2["lat_m"] * 100.0, y0, y1, rt, row_h)
                for i in range(0, len(pts2) - 2, 3):
                    dr.line([pts2[i], pts2[i + 1]], fill=(130, 95, 170), width=1)
            dr.line(to_xy(u4, arr["lat_m"] * 100.0, y0, y1, rt, row_h), fill=(210, 135, 255), width=2)
            for f in np.where(arr["waddle_mask"])[0][::2]:
                xx = int(pad_l + u4[f] * (W - pad_l - pad_r))
                yy = int(rt + row_h * (1.0 - np.clip((arr["lat_m"][f] * 100.0 - y0) / (y1 - y0), 0, 1)))
                dr.ellipse([xx - 3, yy - 3, xx + 3, yy + 3], fill=(255, 50, 80))

        elif ri == 3:
            dr.line(to_xy(u4, arr["foot_am"], y0, y1, rt, row_h), fill=(70, 210, 255), width=2)
            dr.line(to_xy(u4, arr["hips_am"], y0, y1, rt, row_h), fill=(255, 215, 70), width=2)

        elif ri == 4:
            yy = int(rt + row_h * (1.0 - (220.0 - y0) / (y1 - y0)))
            dr.line([(pad_l, yy), (W - pad_r, yy)], fill=(200, 60, 60))
            if stage2 is not None:
                u2 = np.linspace(0.0, 1.0, stage2["n_frames"])
                pts2 = to_xy(u2, stage2["foot_jm"], y0, y1, rt, row_h)
                for i in range(0, len(pts2) - 2, 3):
                    dr.line([pts2[i], pts2[i + 1]], fill=(60, 120, 150), width=1)
            dr.line(to_xy(u4, arr["foot_jm"], y0, y1, rt, row_h), fill=(70, 210, 255), width=2)
            dr.line(to_xy(u4, arr["hips_jm"], y0, y1, rt, row_h), fill=(255, 215, 70), width=2)
            for f in np.where(arr["jerk_mask"])[0]:
                xx = int(pad_l + u4[f] * (W - pad_l - pad_r))
                yv = max(arr["foot_jm"][f], arr["hips_jm"][f])
                yy = int(rt + row_h * (1.0 - np.clip((yv - y0) / (y1 - y0), 0, 1)))
                dr.ellipse([xx - 4, yy - 4, xx + 4, yy + 4], fill=(255, 40, 40))

    img.save(out_path)


def draw_long_exposure_and_trails(stage4: dict[str, Any], live_frames_dir: Path | None, out_path: Path) -> None:
    """@gtanczyk-style side-by-side: (Left) long-exposure ghosting on live frames, (Right) color-coded skeleton trails + red anomalies."""
    W, H = 1600, 720
    canvas = Image.new("RGB", (W, H), (14, 15, 20))
    dr = ImageDraw.Draw(canvas)
    arr = stage4["_arrays"]
    frames = arr["frames"]
    n = len(frames)

    # LEFT HALF: Long-exposure ghosting of live WebGPU frames (0.8s trail auto-zoomed tightly onto the actor!)
    lw = W // 2 - 20
    lh = H - 64
    if live_frames_dir and live_frames_dir.exists():
        pngs = sorted(live_frames_dir.glob("*.png")) or sorted(live_frames_dir.glob("*.jpg"))
        if len(pngs) >= 12:
            # Compute clean static street background via median of 9 spread frames so we auto-locate Auntie!
            bg_samples = [np.asarray(Image.open(pngs[int(i * (len(pngs) - 1) / 8)]).convert("RGB"), dtype=np.float32) for i in range(9)]
            bg_med = np.median(np.stack(bg_samples, axis=0), axis=0)
            ih, iw = bg_med.shape[:2]

            cw, ch = lw // 2 - 6, lh // 2 - 6
            centers = [int(len(pngs) * p) for p in (0.18, 0.36, 0.54, 0.68)]
            labels = ["Left curb drop (0.7s exp, zoom)", "Mid-road A (0.7s exp, zoom)", "Mid-road B (0.7s exp, zoom)", "Right curb up (0.7s exp, zoom)"]
            for ci, (cidx, lbl) in enumerate(zip(centers, labels)):
                win = pngs[max(0, cidx - 4):min(len(pngs), cidx + 4)]
                mid_im = np.asarray(Image.open(pngs[cidx]).convert("RGB"), dtype=np.float32)
                roi_x0, roi_x1 = int(iw * 0.46), int(iw * 0.86)
                roi_y0, roi_y1 = int(ih * 0.50), int(ih * 0.88)
                dark_diff = np.mean(bg_med[roi_y0:roi_y1, roi_x0:roi_x1] - mid_im[roi_y0:roi_y1, roi_x0:roi_x1], axis=2)
                ys, xs = np.where(dark_diff > 14.0)
                if len(xs) > 35:
                    cx, cy = roi_x0 + int(np.median(xs)), roi_y0 + int(np.median(ys))
                else:
                    cx, cy = int(iw * 0.65), int(ih * 0.72)
                # Tight 4.2x zoom box preserving aspect ratio
                box_h = int(ih * 0.24)
                box_w = int(box_h * (cw / ch))
                x0 = max(0, min(iw - box_w, cx - box_w // 2))
                y0 = max(0, min(ih - box_h, cy - box_h // 2))
                x1, y1 = x0 + box_w, y0 + box_h

                acc = None
                wsum = 0.0
                for wi, fp in enumerate(win):
                    im = np.asarray(Image.open(fp).convert("RGB"), dtype=np.float32)[y0:y1, x0:x1]
                    wt = 0.62 ** (len(win) - 1 - wi)
                    acc = im * wt if acc is None else acc + im * wt
                    wsum += wt
                base_im = np.clip(acc / max(wsum, 1e-6), 0, 255).astype(np.uint8)
                pil_c = Image.fromarray(base_im).resize((cw, ch), Image.Resampling.LANCZOS)
                ox = 12 + (ci % 2) * (cw + 8)
                oy = 44 + (ci // 2) * (ch + 8)
                canvas.paste(pil_c, (ox, oy))
                dr.rectangle([ox, oy, ox + cw, oy + 20], fill=(0, 0, 0))
                dr.text((ox + 6, oy + 4), lbl, fill=(235, 240, 250))

    dr.text((14, 14), f"LONG EXPOSURE LIVE RENDER (0.8s trail) | {stage4['actor_id']}", fill=(235, 240, 250))

    # RIGHT HALF: Side-profile + Top-down Color-Coded Skeleton Motion Trails + Red Anomaly Flags
    rx0 = W // 2 + 8
    rw = W - rx0 - 14
    dr.text((rx0, 14), "SKELETON MOTION TRAILS (Gold=Pelvis, Cyan=L-Leg, Mag=R-Leg, Green=Arms, RED=Anomaly)", fill=(235, 240, 250))

    # Subpanel 1 (top right): Side profile (s_arc vs world_y) with skeleton sticks every 10 frames + continuous trails
    sp_top, sp_h = 44, (H - 76) // 2
    dr.rectangle([rx0, sp_top, rx0 + rw, sp_top + sp_h], fill=(18, 20, 28), outline=(55, 62, 78))
    s_arc = arr["s_arc"]
    s_max = max(float(s_arc[-1]), 1.0)
    y_min = float(arr["terrain_y"].min()) - 0.08
    y_max = float(arr["terrain_y"].max()) + 1.72

    def map_side(s_val, y_val):
        x = rx0 + 18 + (s_val / s_max) * (rw - 36)
        y = sp_top + sp_h - 14 - ((y_val - y_min) / max(y_max - y_min, 1e-6)) * (sp_h - 28)
        return (x, y)

    # Terrain line
    tpts = [map_side(s_arc[i], arr["terrain_y"][i]) for i in range(n)]
    dr.line(tpts, fill=(105, 115, 135), width=2)

    # Skeleton sticks every ~14 frames (ghosted) + world joint trails
    def local_to_world_y_s(f_idx, key):
        kf = frames[f_idx]
        p = kf.get(key)
        if p is None:
            return None
        # Local Blender: -y is forward along actor heading, z is height above root_y
        s_pt = s_arc[f_idx] - float(p[1])
        y_pt = float(kf["root"][1]) + float(p[2])
        return map_side(s_pt, y_pt)

    bones = [
        ("pelvis", "spine_03", (180, 150, 60)),
        ("spine_03", "head_tail", (190, 190, 210)),
        ("thigh_l", "calf_l", (45, 130, 160)),
        ("calf_l", "foot_l", (55, 165, 200)),
        ("thigh_r", "calf_r", (150, 55, 135)),
        ("calf_r", "foot_r", (190, 75, 170)),
        ("shoulder_l", "elbow_l", (55, 150, 85)),
        ("elbow_l", "wrist_l", (70, 185, 105)),
    ]
    step_sk = max(6, n // 26)
    for f in range(0, n, step_sk):
        for a, b, col in bones:
            pa, pb = local_to_world_y_s(f, a), local_to_world_y_s(f, b)
            if pa and pb:
                dr.line([pa, pb], fill=col, width=1)

    # Continuous joint trails
    for key, col, wd in [
        ("pelvis", (255, 215, 70), 2),
        ("head_tail", (235, 240, 250), 1),
        ("foot_l", (70, 225, 255), 2),
        ("foot_r", (255, 105, 225), 2),
        ("wrist_l", (95, 235, 130), 1),
    ]:
        pts = [local_to_world_y_s(f, key) for f in range(n)]
        pts = [p for p in pts if p is not None]
        if len(pts) >= 2:
            dr.line(pts, fill=col, width=wd)

    # Plot bright RED anomaly halos on side profile
    cp = arr["coat_protrusion_m"] * 100.0
    for f in range(n):
        if arr["back_mask"][f] or arr["stall_mask"][f]:
            pt = local_to_world_y_s(f, "pelvis")
            if pt:
                r = 5 if arr["back_mask"][f] else 3
                dr.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill=(255, 35, 35))
        if arr["high_kick_mask"][f]:
            pt = local_to_world_y_s(f, "foot_l" if arr["fl_lift"][f] >= arr["fr_lift"][f] else "foot_r")
            if pt:
                dr.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=(255, 70, 30))
        if cp[f] > 16.5 and f % 3 == 0:
            pt = local_to_world_y_s(f, "calf_l")
            if pt:
                dr.rectangle([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=(255, 140, 20))
    dr.text((rx0 + 8, sp_top + 6), "Side Profile: Skeleton Trails + Red (Stall/Backward/High-Kick) + Orange (Coat Knee Spike)", fill=(205, 215, 230))

    # Subpanel 2 (bottom right): Top-down corridor (s_arc vs lateral pelvis & feet offset) -> reveals waddle instantly!
    td_top = sp_top + sp_h + 14
    td_h = H - td_top - 14
    dr.rectangle([rx0, td_top, rx0 + rw, td_top + td_h], fill=(18, 20, 28), outline=(55, 62, 78))
    lat_lim = 0.28  # +-28 cm corridor

    def map_top(s_val, lat_val):
        x = rx0 + 18 + (s_val / s_max) * (rw - 36)
        y = td_top + td_h * 0.5 - (np.clip(lat_val, -lat_lim, lat_lim) / lat_lim) * (td_h * 0.44)
        return (x, y)

    # +-3.5 cm physiological pelvis band
    y_hi = map_top(0, +0.035)[1]
    y_lo = map_top(0, -0.035)[1]
    dr.rectangle([rx0 + 18, y_hi, rx0 + rw - 18, y_lo], fill=(24, 42, 34))
    dr.line([map_top(0, 0), map_top(s_max, 0)], fill=(70, 80, 95), width=1)

    # Foot & pelvis lateral trails
    pelv_pts = [map_top(s_arc[i], arr["lat_m"][i]) for i in range(n)]
    fl_pts = [map_top(s_arc[i], arr["lat_m"][i] + float(frames[i]["foot_l"][0])) for i in range(n)]
    fr_pts = [map_top(s_arc[i], arr["lat_m"][i] + float(frames[i]["foot_r"][0])) for i in range(n)]
    dr.line(fl_pts, fill=(55, 185, 225), width=2)
    dr.line(fr_pts, fill=(225, 85, 195), width=2)
    dr.line(pelv_pts, fill=(255, 215, 70), width=3)
    for f in np.where(arr["waddle_mask"])[0][::2]:
        pt = pelv_pts[f]
        dr.ellipse([pt[0] - 4, pt[1] - 4, pt[0] + 4, pt[1] + 4], fill=(255, 45, 70))
    dr.text((rx0 + 8, td_top + 6), "Top-Down Corridor (+-28cm): Pelvis Lateral Waddle (Gold, green band=+-3.5cm) & Foot Tracks (Cyan/Mag)", fill=(205, 215, 230))

    canvas.save(out_path)


def extract_video_strip(video_path: Path, n_panels: int, panel_size: tuple[int, int]) -> list[Image.Image]:
    """Extract n_panels evenly spaced frames from an MP4 via ffmpeg."""
    if not video_path.exists():
        return []
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
        capture_output=True, text=True, check=False,
    )
    dur = float(probe.stdout.strip() or 10.0)
    imgs = []
    tmp_dir = Path("/tmp/anim_debug_frames")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_panels):
        t = dur * (0.08 + 0.84 * i / max(n_panels - 1, 1))
        out_f = tmp_dir / f"{video_path.stem}_{i:02d}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(video_path), "-frames:v", "1", "-q:v", "3", str(out_f)],
            check=False,
        )
        if out_f.exists():
            im = Image.open(out_f).convert("RGB")
            im.thumbnail(panel_size, Image.Resampling.LANCZOS)
            bg = Image.new("RGB", panel_size, (18, 20, 26))
            bg.paste(im, ((panel_size[0] - im.width) // 2, (panel_size[1] - im.height) // 2))
            imgs.append(bg)
    return imgs


def draw_stage_compare_strip(
    source_video: Path | None,
    c4_preview: Path | None,
    live_frames_dir: Path | None,
    out_path: Path,
    actor_id: str,
) -> None:
    n_cols = 6
    pw, ph = 280, 180
    rows_data = []
    if source_video and source_video.exists():
        rows_data.append(("Stage 1: Original AI Video", extract_video_strip(source_video, n_cols, (pw, ph))))
    if c4_preview and c4_preview.exists():
        rows_data.append(("Stage 2: Raw Cartwheel Comic 4", extract_video_strip(c4_preview, n_cols, (pw, ph))))
    if live_frames_dir and live_frames_dir.exists():
        pngs = sorted(live_frames_dir.glob("*.png")) or sorted(live_frames_dir.glob("*.jpg"))
        if pngs:
            bg_samples = [np.asarray(Image.open(pngs[int(i * (len(pngs) - 1) / max(min(8, len(pngs) - 1), 1))]).convert("RGB"), dtype=np.float32) for i in range(min(9, len(pngs)))]
            bg_med = np.median(np.stack(bg_samples, axis=0), axis=0)
            ih, iw = bg_med.shape[:2]
            live_ims = []
            for i in range(n_cols):
                idx = int((0.12 + 0.60 * i / max(n_cols - 1, 1)) * (len(pngs) - 1))
                im_np = np.asarray(Image.open(pngs[idx]).convert("RGB"), dtype=np.float32)
                roi_x0, roi_x1 = int(iw * 0.46), int(iw * 0.86)
                roi_y0, roi_y1 = int(ih * 0.50), int(ih * 0.88)
                dark_diff = np.mean(bg_med[roi_y0:roi_y1, roi_x0:roi_x1] - im_np[roi_y0:roi_y1, roi_x0:roi_x1], axis=2)
                ys, xs = np.where(dark_diff > 14.0)
                cx, cy = (roi_x0 + int(np.median(xs)), roi_y0 + int(np.median(ys))) if len(xs) > 35 else (int(iw * 0.65), int(ih * 0.72))
                box_h = int(ih * 0.23)
                box_w = int(box_h * (pw / ph))
                x0 = max(0, min(iw - box_w, cx - box_w // 2))
                y0 = max(0, min(ih - box_h, cy - box_h // 2))
                im = Image.fromarray(im_np[y0:y0 + box_h, x0:x0 + box_w].astype(np.uint8)).resize((pw, ph), Image.Resampling.LANCZOS)
                live_ims.append(im)
            rows_data.append((f"Stage 4: Live WebGPU Auto-Zoom ({actor_id})", live_ims))

    if not rows_data:
        return
    W = n_cols * pw + (n_cols + 1) * 8
    H = len(rows_data) * (ph + 28) + 16
    sheet = Image.new("RGB", (W, H), (14, 15, 20))
    dr = ImageDraw.Draw(sheet)
    for ri, (label, ims) in enumerate(rows_data):
        ry = 10 + ri * (ph + 28)
        dr.text((10, ry), label, fill=(235, 240, 250))
        for ci, im in enumerate(ims):
            sheet.paste(im, (8 + ci * (pw + 8), ry + 20))
    sheet.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--actor", required=True)
    ap.add_argument("--actor-dir", default=None)
    ap.add_argument("--bvh", default=None)
    ap.add_argument("--source-video", default=None)
    ap.add_argument("--c4-preview", default=None)
    ap.add_argument("--live-frames", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    scene_dir = Path(args.scene)
    if not scene_dir.is_absolute():
        scene_dir = REPO / scene_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    actor_dir_ov = (Path(args.actor_dir) if Path(args.actor_dir).is_absolute() else REPO / args.actor_dir) if args.actor_dir else None
    stage2 = analyze_bvh_stage2(Path(args.bvh) if Path(args.bvh).is_absolute() else REPO / args.bvh) if args.bvh else None
    stage4 = analyze_stage4(scene_dir, args.actor, actor_dir_ov)

    draw_derivatives_dashboard(stage4, stage2, out_dir / "derivatives_dashboard.png")
    live_dir = (Path(args.live_frames) if Path(args.live_frames).is_absolute() else REPO / args.live_frames) if args.live_frames else None
    draw_long_exposure_and_trails(stage4, live_dir, out_dir / "long_exposure_trails.png")
    src_v = (Path(args.source_video) if Path(args.source_video).is_absolute() else REPO / args.source_video) if args.source_video else None
    c4_p = (Path(args.c4_preview) if Path(args.c4_preview).is_absolute() else REPO / args.c4_preview) if args.c4_preview else None
    draw_stage_compare_strip(src_v, c4_p, live_dir, out_dir / "stage_compare_strip.png", args.actor)

    report = {
        "stage2_raw_bvh": {k: v for k, v in stage2.items() if not isinstance(v, np.ndarray)} if stage2 else None,
        "stage4_final": {k: v for k, v in stage4.items() if k != "_arrays"},
    }
    (out_dir / "anim_debug_report.json").write_text(json.dumps(report, indent=2))
    print(f"=== ANIM DEBUG: {args.actor} | GATES {stage4['passed']}/{stage4['total_gates']} ===")
    for k, g in stage4["gates"].items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] {k:22s}: {g['detail']}")
    print("Wrote:", out_dir / "derivatives_dashboard.png")
    print("Wrote:", out_dir / "long_exposure_trails.png")
    if (out_dir / "stage_compare_strip.png").exists():
        print("Wrote:", out_dir / "stage_compare_strip.png")


if __name__ == "__main__":
    main()
