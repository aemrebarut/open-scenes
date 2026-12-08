"""Reusable 3-View Wheeled-Prop & Non-Holonomic Tire-Trail Diagnostic Generator.

Renders a high-clarity PNG diagnostic sheet showing:
  1. Top-Down Plan View (Bay XZ): garage doorway walls, cargo drop box, door-opener
     clearance circle, courier pelvis path, and LEFT + RIGHT pneumatic tire tracks
     color-coded by lateral wheel slip (green = < 1 mm/f pure rolling, red = sideways skating!).
  2. Side Elevation / Velocity & Tilt Profile: signed rolling velocity (forward vs reverse),
     hand-truck tilt angle, and independent left/right wheel angular velocity.
  3. Quantitative Lateral Wheel Slip & Hand-Compliance Plot over time (mm/frame & cm),
     with clear PASS/FAIL gate lines (`< 2.0 mm/f` lateral wheel slip).

Can be run standalone on any scene's `kinematics.json` or called directly during baking.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np


def render_wheeled_prop_diagnostic(
    out_png: Path,
    fps: float,
    root_xz: np.ndarray,
    dolly_xz: np.ndarray,
    dolly_yaw: np.ndarray,
    dolly_tilt: np.ndarray,
    wheel_L_xz: np.ndarray,
    wheel_R_xz: np.ndarray,
    lat_slip_mm: np.ndarray,
    hand_deflect_cm: Optional[np.ndarray] = None,
    title: str = "Wheeled Prop Physics Audit (MuJoCo Non-Holonomic)",
    t_markers: Optional[dict] = None,
    bay_w: float = 2.548,
    cargo_xz: tuple[float, float] = (-0.42, -0.695),
    opener_xz: tuple[float, float] = (0.52, -0.35),
):
    from PIL import Image, ImageDraw

    W, H = 1600, 920
    img = Image.new("RGB", (W, H), (18, 20, 26))
    dr = ImageDraw.Draw(img)

    # Panel 1 (left 920x840): Top-Down Plan View focused on doorway & turnaround apron!
    # World bounds: x in [-2.8, +1.8], z in [-1.4, +3.2] (note: -z is UP into garage bay, +z is DOWN toward camera!)
    p1 = (30, 56, 910, 890)
    dr.rectangle(p1, fill=(24, 27, 34), outline=(70, 76, 92), width=2)
    x_min, x_max = -2.6, 1.8
    z_min, z_max = -1.4, 2.8

    def w2p(x: float, z: float):
        u = (x - x_min) / (x_max - x_min)
        v = (z - z_min) / (z_max - z_min)  # -z (into bay) at TOP, +z (toward camera) at BOTTOM!
        px = p1[0] + 20 + u * (p1[2] - p1[0] - 40)
        py = p1[1] + 20 + v * (p1[3] - p1[1] - 40)
        return (px, py)

    # 0.5 m grid lines
    for gx in np.arange(-2.5, 2.0, 0.5):
        a, b = w2p(gx, z_min), w2p(gx, z_max)
        dr.line([a, b], fill=(38, 42, 52), width=1)
        dr.text((a[0] - 12, p1[3] - 18), f"{gx:+.1f}", fill=(110, 118, 136))
    for gz in np.arange(-1.0, 3.0, 0.5):
        a, b = w2p(x_min, gz), w2p(x_max, gz)
        dr.line([a, b], fill=(38, 42, 52), width=1)
        dr.text((p1[0] + 4, a[1] - 6), f"z={gz:+.1f}", fill=(110, 118, 136))

    # Garage bay walls (matching IMG_2757.jpg!)
    hw = bay_w * 0.5
    wall_pts = [w2p(-hw, 0.0), w2p(-hw, -1.35), w2p(+hw, -1.35), w2p(+hw, 0.0)]
    dr.line(wall_pts, fill=(195, 200, 212), width=4)
    # Doorway sill dashed line
    dr.line([w2p(-hw, 0.0), w2p(+hw, 0.0)], fill=(120, 130, 150), width=2)
    dr.text(w2p(-hw + 0.08, -1.30), "GARAGE BAY INTERIOR (-z)", fill=(165, 175, 195))
    dr.text(w2p(-hw + 0.08, 0.06), "DOORWAY SILL (z=0)", fill=(130, 140, 160))

    # Cargo 4U cases box
    cx0, cz0 = cargo_xz
    cb_tl, cb_br = w2p(cx0 - 0.27, cz0 - 0.22), w2p(cx0 + 0.27, cz0 + 0.22)
    dr.rectangle([cb_tl, cb_br], fill=(52, 60, 74), outline=(170, 185, 210), width=2)
    dr.text((cb_tl[0] + 6, cb_tl[1] + 6), "4U CASES", fill=(215, 225, 240))

    # Door-opener body + 0.45 m personal clearance circle
    ox, oz = opener_xz
    o_c = w2p(ox, oz)
    r_px = int(0.45 / (x_max - x_min) * (p1[2] - p1[0] - 40))
    dr.ellipse([o_c[0] - r_px, o_c[1] - r_px, o_c[0] + r_px, o_c[1] + r_px], outline=(230, 170, 70), width=2)
    dr.ellipse([o_c[0] - 6, o_c[1] - 6, o_c[0] + 6, o_c[1] + 6], fill=(245, 190, 90))
    dr.text((o_c[0] + 10, o_c[1] - 12), "DOOR-OPENER", fill=(245, 190, 90))

    # Draw courier pelvis trail (thin cool blue)
    N = len(root_xz)
    pelv_pts = [w2p(float(root_xz[k, 0]), float(root_xz[k, 1])) for k in range(N)]
    for k in range(1, N):
        if x_min <= root_xz[k, 0] <= x_max and z_min <= root_xz[k, 1] <= z_max:
            dr.line([pelv_pts[k - 1], pelv_pts[k]], fill=(80, 140, 235), width=2)

    # Draw LEFT and RIGHT tire trails color-coded by lateral wheel slip!
    # Green = < 0.5 mm/f, Yellow = 2 mm/f, Red = >= 8 mm/f (sideways scrub!)
    def slip_color(mm: float):
        u = max(0.0, min(1.0, (mm - 0.3) / 7.5))
        if u < 0.5:
            s = u * 2.0
            return (int(55 + 200 * s), int(225 - 20 * s), int(110 - 80 * s))
        s = (u - 0.5) * 2.0
        return (255, int(205 - 165 * s), int(30 + 20 * s))

    for k in range(1, N):
        col = slip_color(float(lat_slip_mm[k]))
        for arr_w in (wheel_L_xz, wheel_R_xz):
            if x_min <= arr_w[k, 0] <= x_max and z_min <= arr_w[k, 1] <= z_max:
                a = w2p(float(arr_w[k - 1, 0]), float(arr_w[k - 1, 1]))
                b = w2p(float(arr_w[k, 0]), float(arr_w[k, 1]))
                dr.line([a, b], fill=col, width=3)

    # Draw hand-truck axle bars + heading tick every 0.45 s during turnaround/exit
    step_k = max(1, int(round(fps * 0.40)))
    for k in range(0, N, step_k):
        if not (x_min <= dolly_xz[k, 0] <= x_max and z_min <= dolly_xz[k, 1] <= z_max):
            continue
        pL = w2p(float(wheel_L_xz[k, 0]), float(wheel_L_xz[k, 1]))
        pR = w2p(float(wheel_R_xz[k, 0]), float(wheel_R_xz[k, 1]))
        dr.line([pL, pR], fill=(235, 240, 250), width=2)
        ax_m = 0.5 * (wheel_L_xz[k] + wheel_R_xz[k])
        fwd = np.array([math.sin(dolly_yaw[k]), math.cos(dolly_yaw[k])])
        tip = ax_m + fwd * 0.24
        dr.line([w2p(float(ax_m[0]), float(ax_m[1])), w2p(float(tip[0]), float(tip[1]))], fill=(255, 255, 255), width=2)

    # Legend in Panel 1
    dr.text((p1[0] + 16, 18), title, fill=(240, 244, 252))
    dr.text((p1[0] + 16, p1[1] + 8), "BLUE = Courier Pelvis   |   GREEN->RED = Left/Right Tire Tracks (Lateral Slip mm/f)   |   WHITE = Axle + Heading", fill=(185, 195, 212))

    # Panel 2 (top right): Lateral Wheel Slip (mm/frame) over time
    p2 = (940, 56, 1570, 445)
    dr.rectangle(p2, fill=(24, 27, 34), outline=(70, 76, 92), width=2)
    t_arr = np.arange(N) / float(fps)
    t_max = max(float(t_arr[-1]), 1.0)
    y_slip_max = max(5.0, float(np.percentile(lat_slip_mm, 99.5)) * 1.25)

    def plot_series(box, ys, y_min_v, y_max_v, col, width=2):
        pts = []
        for k in range(N):
            px = box[0] + 45 + (t_arr[k] / t_max) * (box[2] - box[0] - 60)
            u = (float(ys[k]) - y_min_v) / max(y_max_v - y_min_v, 1e-6)
            py = box[3] - 28 - max(0.0, min(1.0, u)) * (box[3] - box[1] - 56)
            pts.append((px, py))
        dr.line(pts, fill=col, width=width)

    # 2.0 mm/f gate line
    u_gate = 2.0 / y_slip_max
    y_gate = p2[3] - 28 - min(1.0, u_gate) * (p2[3] - p2[1] - 56)
    dr.line([(p2[0] + 45, y_gate), (p2[2] - 15, y_gate)], fill=(90, 210, 120), width=1)
    dr.text((p2[2] - 145, y_gate - 14), "GATE 2.0 mm/f", fill=(90, 210, 120))
    plot_series(p2, lat_slip_mm, 0.0, y_slip_max, (255, 110, 90), width=2)

    if t_markers:
        for lbl, tv in t_markers.items():
            px = p2[0] + 45 + (tv / t_max) * (p2[2] - p2[0] - 60)
            dr.line([(px, p2[1] + 28), (px, p2[3] - 28)], fill=(90, 98, 118), width=1)
            dr.text((px + 3, p2[1] + 30), lbl, fill=(170, 180, 200))

    max_sl = float(lat_slip_mm.max())
    mean_sl = float(lat_slip_mm.mean())
    p95_sl = float(np.percentile(lat_slip_mm, 95))
    dr.text((p2[0] + 12, p2[1] + 8), f"LATERAL WHEEL SLIP (mm/f)  |  max={max_sl:.2f}  p95={p95_sl:.2f}  mean={mean_sl:.3f}", fill=(245, 195, 180))
    dr.text((p2[0] + 6, p2[1] + 28), f"{y_slip_max:.1f}", fill=(130, 140, 160))
    dr.text((p2[0] + 6, p2[3] - 36), "0.0", fill=(130, 140, 160))

    # Panel 3 (bottom right): Dolly Heading (deg) & Signed Rolling Velocity (m/s) + Hand Deflection (cm)
    p3 = (940, 475, 1570, 890)
    dr.rectangle(p3, fill=(24, 27, 34), outline=(70, 76, 92), width=2)
    axle_mid = 0.5 * (wheel_L_xz + wheel_R_xz)
    v_fwd = np.zeros(N)
    for k in range(1, N):
        dp = axle_mid[k] - axle_mid[k - 1]
        ym = 0.5 * (dolly_yaw[k] + dolly_yaw[k - 1])
        v_fwd[k] = float(np.dot(dp, [math.sin(ym), math.cos(ym)])) * fps

    # Zero line for v_fwd
    y_zero = p3[3] - 28 - 0.5 * (p3[3] - p3[1] - 56)
    dr.line([(p3[0] + 45, y_zero), (p3[2] - 15, y_zero)], fill=(65, 72, 88), width=1)
    plot_series(p3, v_fwd, -1.6, +1.6, (85, 200, 255), width=2)
    if hand_deflect_cm is not None:
        plot_series(p3, hand_deflect_cm, 0.0, 20.0, (255, 205, 85), width=2)
    if t_markers:
        for lbl, tv in t_markers.items():
            px = p3[0] + 45 + (tv / t_max) * (p3[2] - p3[0] - 60)
            dr.line([(px, p3[1] + 28), (px, p3[3] - 28)], fill=(90, 98, 118), width=1)
    hd_txt = f"  |  YELLOW: Hand Defl max={float(hand_deflect_cm.max()):.1f}cm mean={float(hand_deflect_cm.mean()):.1f}cm" if hand_deflect_cm is not None else ""
    dr.text((p3[0] + 12, p3[1] + 8), f"CYAN: Signed Wheel Roll Vel (-1.6..+1.6 m/s){hd_txt}", fill=(175, 225, 250))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    return {"max_lat_slip_mm": round(max_sl, 3), "p95_lat_slip_mm": round(p95_sl, 3), "mean_lat_slip_mm": round(mean_sl, 4)}
