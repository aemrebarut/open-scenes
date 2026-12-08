#!/usr/bin/env python3
"""3D-to-Plate Camera Projection & Top-Down Site-Plan Probe (`harness/lib/plate_probe.py`).

Catches 3D alignment bugs (curb edges, doorway sills, wheel-stop clearances, machine paths) in 2 seconds
BEFORE running a Blender bake, using the exact camera intrinsics from `bundle.json["air"]` and ground plane
from `proxy/model/model.json`.

Modes:
  1. Plate 3D Overlay:
       python3 harness/lib/plate_probe.py scenes/02a-night-laundry \
         --lines '[{"label":"alley","color":"#38bdf8","pts":[[1.5,0,28],[3.5,0,28]]}]' \
         --crop 900,300,1920,1080 --out scratch/probe_02a.png
       (Set y="ground" in any [x, "ground", z] point to auto-snap to road_y(x, z)!)
  2. Top-Down Metric XZ Site & Wind Plan:
       python3 harness/lib/plate_probe.py scenes/02a-night-laundry --site-plan --out scratch/site_probe_02a.png
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def load_scene_cam(sd: Path):
    b = json.loads((sd / "bundle/bundle.json").read_text())
    air = b.get("air", {})
    fx = float(air.get("fx", 0.85))
    fy = float(air.get("fy", 1.50))
    m_path = sd / "proxy/model/model.json"
    if m_path.exists():
        m = json.loads(m_path.read_text())
        up = np.array(m["frame"]["up"], np.float32)
        g0 = float(m["frame"]["ground_m"])
    else:
        up = np.array([0.0, 1.0, 0.0], np.float32)
        g0 = -1.65

    def road_y(x, z):
        return float((g0 - x * up[0] - z * up[2]) / up[1])

    return b, fx, fy, up, g0, road_y


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def render_plate_overlay(sd: Path, lines_spec, boxes_spec, crop_spec, out_p: Path, image_override=None):
    b, fx, fy, _, _, road_y = load_scene_cam(sd)
    img_p = Path(image_override) if image_override else (sd / "bundle/base.jpg")
    im = Image.open(img_p).convert("RGB")
    W, H = im.size
    dr = ImageDraw.Draw(im)

    def proj(x, y, z):
        if y == "ground":
            y = road_y(x, z)
        elif isinstance(y, str) and y.startswith("ground+"):
            y = road_y(x, z) + float(y.split("+", 1)[1])
        elif isinstance(y, str) and y.startswith("ground-"):
            y = road_y(x, z) - float(y.split("-", 1)[1])
        return ((0.5 + (float(x) / float(z)) * fx) * W, (0.5 - (float(y) / float(z)) * fy) * H)

    for ln in lines_spec:
        col = hex_rgb(ln.get("color", "#38bdf8"))
        pts = [proj(*p) for p in ln["pts"]]
        if len(pts) >= 2:
            dr.line(pts, fill=col, width=max(2, W // 1100))
        for px, py in pts:
            r = max(3, W // 700)
            dr.ellipse([px - r, py - r, px + r, py + r], fill=col)
        if ln.get("label") and pts:
            dr.text((pts[0][0] + 6, pts[0][1] - 12), ln["label"], fill=col)

    for bx in boxes_spec:
        col = hex_rgb(bx.get("color", "#f59e0b"))
        x0, x1 = bx["x"]
        z0, z1 = bx["z"]
        y0_spec, y1_spec = bx.get("y", ["ground", "ground+1.0"])
        corners = [
            proj(x0, y0_spec, z0), proj(x1, y0_spec, z0), proj(x1, y0_spec, z1), proj(x0, y0_spec, z1),
            proj(x0, y1_spec, z0), proj(x1, y1_spec, z0), proj(x1, y1_spec, z1), proj(x0, y1_spec, z1),
        ]
        for a, b_i in [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]:
            dr.line([corners[a], corners[b_i]], fill=col, width=max(2, W // 1200))
        if bx.get("label"):
            dr.text((corners[4][0] + 6, corners[4][1] - 14), bx["label"], fill=col)

    if crop_spec:
        # Accept pixel coords in 1920x1080 space OR normalized 0..1 coords!
        vals = [float(v) for v in crop_spec.split(",")]
        if max(vals) <= 1.01:
            box = (int(vals[0] * W), int(vals[1] * H), int(vals[2] * W), int(vals[3] * H))
        else:
            sx, sy = W / 1920.0, H / 1080.0
            box = (int(vals[0] * sx), int(vals[1] * sy), int(vals[2] * sx), int(vals[3] * sy))
        im = im.crop(box)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_p)
    print(f"PROBE_OVERLAY -> {out_p} ({im.size[0]}x{im.size[1]}, fx={fx:.4f}, fy={fy:.4f})")


def render_site_plan(sd: Path, out_p: Path):
    b, fx, fy, _, _, _ = load_scene_cam(sd)
    W, H = 960, 720
    im = Image.new("RGB", (W, H), (11, 15, 23))
    dr = ImageDraw.Draw(im)

    # Determine metric XZ bounds from wind volume or scene defaults
    wjson_p = sd / "bundle/wind.json"
    if wjson_p.exists():
        wj = json.loads(wjson_p.read_text())
        ox, _, oz = wj["origin_m"]
        ex, _, ez = wj["extent_m"]
        x_lo, x_hi = ox, ox + ex
        z_lo, z_hi = max(0.0, oz), oz + ez
    else:
        x_lo, x_hi, z_lo, z_hi = -12.0, 14.0, 0.0, 38.0

    pad = 54
    sx = lambda x: int(pad + (x - x_lo) / max(x_hi - x_lo, 1e-3) * (W - 2 * pad))
    sz = lambda z: int(H - pad - (z - z_lo) / max(z_hi - z_lo, 1e-3) * (H - 2 * pad))

    # Metric 2m grid
    for gx in range(int(math.floor(x_lo)), int(math.ceil(x_hi)) + 1, 2):
        px = sx(gx)
        dr.line([(px, pad), (px, H - pad)], fill=(22, 32, 50), width=1)
        if gx % 4 == 0:
            dr.text((px - 10, H - pad + 8), f"{gx:+d}m", fill=(100, 116, 139))
    for gz in range(int(math.floor(z_lo)), int(math.ceil(z_hi)) + 1, 2):
        pz = sz(gz)
        dr.line([(pad, pz), (W - pad, pz)], fill=(22, 32, 50), width=1)
        if gz % 4 == 0:
            dr.text((8, pz - 6), f"z={gz}m", fill=(100, 116, 139))

    # Camera frustum rays from (0, 0)
    hfov_tan = 0.5 / fx
    z_far = z_hi
    dr.line([(sx(0), sz(0)), (sx(-z_far * hfov_tan), sz(z_far))], fill=(56, 189, 248), width=1)
    dr.line([(sx(0), sz(0)), (sx(+z_far * hfov_tan), sz(z_far))], fill=(56, 189, 248), width=1)
    dr.ellipse([sx(0) - 5, sz(0) - 5, sx(0) + 5, sz(0) + 5], fill=(56, 189, 248))
    dr.text((sx(0) + 8, sz(0) - 6), "CAM (0,0)", fill=(56, 189, 248))

    # Plot lamps from air
    air = b.get("air", {})
    for k, col in [("lamp_wall_m", (251, 191, 36)), ("lamp_far_m", (249, 115, 22))]:
        if k in air:
            lx, _, lz = air[k]
            dr.ellipse([sx(lx) - 5, sz(lz) - 5, sx(lx) + 5, sz(lz) + 5], fill=col)
            dr.text((sx(lx) + 7, sz(lz) - 6), k.replace("_m", ""), fill=col)

    # Plot actor footsteps / mount positions from bundle.json
    for eid, ev in b.get("events", {}).items():
        if ev.get("kind") != "actor":
            continue
        if ev.get("footsteps"):
            pts = [(sx(fs["x"]), sz(fs["z"])) for fs in ev["footsteps"]]
            if len(pts) >= 2:
                dr.line(pts, fill=(52, 211, 153), width=2)
            for px, pz in pts:
                dr.ellipse([px - 2, pz - 2, px + 2, pz + 2], fill=(52, 211, 153))
            dr.text((pts[0][0] + 6, pts[0][1] - 12), eid, fill=(52, 211, 153))
        elif ev.get("mount", {}).get("p0"):
            mx, _, mz = ev["mount"]["p0"]
            dr.rectangle([sx(mx) - 5, sz(mz) - 5, sx(mx) + 5, sz(mz) + 5], fill=(244, 63, 94))
            dr.text((sx(mx) + 8, sz(mz) - 6), eid, fill=(244, 63, 94))

    dr.text((14, 14), f"SITE PLAN (TOP-DOWN XZ)  |  {sd.name}  |  X=[{x_lo:.1f}..{x_hi:.1f}m]  Z=[{z_lo:.1f}..{z_hi:.1f}m]", fill=(226, 232, 240))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_p)
    print(f"SITE_PLAN -> {out_p} ({W}x{H})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--lines", default="[]")
    ap.add_argument("--boxes", default="[]")
    ap.add_argument("--crop", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--site-plan", action="store_true")
    ap.add_argument("--out", default="scratch/plate_probe.png")
    args = ap.parse_args()

    sd = Path(args.scene)
    if args.site_plan:
        render_site_plan(sd, Path(args.out))
    else:
        render_plate_overlay(sd, json.loads(args.lines), json.loads(args.boxes), args.crop, Path(args.out), args.image or None)


if __name__ == "__main__":
    main()
