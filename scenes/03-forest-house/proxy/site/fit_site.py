import json
from pathlib import Path
import numpy as np
import cv2

sd = Path("scenes/03-forest-house")
out_dir = sd / "proxy/site"
out_dir.mkdir(parents=True, exist_ok=True)

z = np.load(sd / "read/moge_raw.npz")
# Camera space: x right, y up, z forward (metres)
P = z["points"].astype(np.float32) * np.array([1.0, -1.0, 1.0], np.float32)
N = z["normal"].astype(np.float32) * np.array([1.0, -1.0, 1.0], np.float32)
D = z["depth"].astype(np.float32)
M = z["mask"].astype(bool) & np.isfinite(D) & np.isfinite(P).all(-1)
K = z["intrinsics"].astype(np.float64)
fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
H, W = D.shape


def ray_at(u, v):
    return np.array([(u - cx) / fx, -(v - cy) / fy, 1.0], np.float64)


def sample_xyz(u, v, rad=5, pct=50):
    x0 = max(0, int(round(u * W)) - rad)
    x1 = min(W, int(round(u * W)) + rad + 1)
    y0 = max(0, int(round(v * H)) - rad)
    y1 = min(H, int(round(v * H)) + rad + 1)
    ok = M[y0:y1, x0:x1]
    pts = P[y0:y1, x0:x1][ok]
    if len(pts) == 0:
        return None
    d = float(np.percentile(pts[:, 2], pct))
    return ray_at(u, v) * d


# 1. True world-UP frame (camera pitch & roll from vertical hero Sitka trunks + stone cottage vertical corners)
vert_lines = [
    ("trunk3", [(0.282, v) for v in np.linspace(0.08, 0.76, 15)]),
    ("trunk4", [(0.335, v) for v in np.linspace(0.08, 0.72, 15)]),
    ("cottage_corner", [(0.556, v) for v in np.linspace(0.635, 0.738, 8)]),
]
up_vecs = []
for name, uvs in vert_lines:
    pts = np.array([p for p in (sample_xyz(u, v, 3, 40) for u, v in uvs) if p is not None])
    if len(pts) >= 4:
        _, _, vt = np.linalg.svd(pts - pts.mean(0))
        d = vt[0]
        if d[1] < 0:
            d = -d
        up_vecs.append(d)
        print(f"plumb {name:15s}: {np.round(d, 4)}")

up_cam = np.mean(up_vecs, axis=0)
up_cam /= np.linalg.norm(up_cam)
# World basis in camera coords (+X right, +Y forward horizontal, +Z vertical up):
# Camera has (+x right, +y up, +z fwd) which is left-handed if (x,y,z), so right=(0,1,0)x(0,0,1)=(+1,0,0) = cross(w_z, w_y)!
w_z = up_cam
cam_fwd = np.array([0.0, 0.0, 1.0])
w_y = cam_fwd - np.dot(cam_fwd, w_z) * w_z
w_y /= np.linalg.norm(w_y)
w_x = np.cross(w_z, w_y)
w_x /= np.linalg.norm(w_x)
R_c2w = np.stack([w_x, w_y, w_z], axis=0)

cam_pitch_deg = float(np.degrees(np.arcsin(np.clip(-w_z[2], -1, 1))))
cam_roll_deg = float(np.degrees(np.arcsin(np.clip(w_z[0], -1, 1))))
print(f"World frame: pitch={cam_pitch_deg:.2f} deg, roll={cam_roll_deg:.2f} deg, up_cam={np.round(w_z, 4)}")


# 2. Fit foreground Sitka trunks & utility pole cylinders
def fit_cylinder(name, u_left_top, u_right_top, v_top, u_left_bot, u_right_bot, v_bot):
    u_top = 0.5 * (u_left_top + u_right_top)
    u_bot = 0.5 * (u_left_bot + u_right_bot)
    z_samples = []
    for t in np.linspace(0.15, 0.85, 9):
        u = u_top + (u_bot - u_top) * t
        v = v_top + (v_bot - v_top) * t
        p = sample_xyz(u, v, rad=5, pct=25)
        if p is not None:
            z_samples.append(p)
    z_samples = np.array(z_samples)
    mean_p = z_samples.mean(0)
    _, _, vt = np.linalg.svd(z_samples - mean_p)
    axis = vt[0]
    if axis[1] < 0:
        axis = -axis

    def closest_on_axis(u, v):
        r = ray_at(u, v)
        r /= np.linalg.norm(r)
        A = np.array([[np.dot(r, r), -np.dot(r, axis)], [-np.dot(r, axis), np.dot(axis, axis)]])
        b = np.array([np.dot(r, mean_p), -np.dot(axis, mean_p)])
        _, t = np.linalg.solve(A, b)
        return mean_p + t * axis

    p_top = closest_on_axis(u_top, v_top)
    p_bot = closest_on_axis(u_bot, v_bot)
    r_top = 0.5 * abs(u_right_top - u_left_top) / fx * p_top[2]
    r_bot = 0.5 * abs(u_right_bot - u_left_bot) / fx * p_bot[2]
    p_top[2] += r_top
    p_bot[2] += r_bot
    return {
        "name": name,
        "base_cam": [round(float(x), 3) for x in p_bot],
        "top_cam": [round(float(x), 3) for x in p_top],
        "radius_base_m": round(float(r_bot), 3),
        "radius_top_m": round(float(r_top), 3),
        "height_m": round(float(np.linalg.norm(p_top - p_bot)), 2),
        "tilt_deg": round(float(np.degrees(np.arccos(np.clip(np.dot(axis, w_z), -1, 1)))), 2),
    }


cylinders = [
    fit_cylinder("sitka_trunk_1_far_left", 0.008, 0.032, 0.10, 0.056, 0.080, 0.705),
    fit_cylinder("sitka_trunk_2_left", 0.088, 0.122, 0.08, 0.128, 0.168, 0.735),
    fit_cylinder("sitka_trunk_3_hero_L", 0.246, 0.289, 0.06, 0.264, 0.308, 0.805),
    fit_cylinder("sitka_trunk_4_hero_R", 0.304, 0.332, 0.06, 0.326, 0.356, 0.765),
    fit_cylinder("utility_pole", 0.428, 0.438, 0.352, 0.426, 0.436, 0.745),
]
for c in cylinders:
    print("CYL:", c)


# 3. Architectural stone cottage + workshop annex plane fits
def fit_plane_in_poly(poly_uv):
    mask = np.zeros((H, W), np.uint8)
    pts_px = np.array([[int(u * W), int(v * H)] for u, v in poly_uv], np.int32)
    cv2.fillPoly(mask, [pts_px], 255)
    sel = (mask > 0) & M
    pts = P[sel][::2].astype(np.float64)
    for _ in range(3):
        c = pts.mean(0)
        q = pts - c
        _, vecs = np.linalg.eigh(q.T @ q)
        n = vecs[:, 0]
        if n[2] > 0:
            n = -n
        dist = np.abs(q @ n)
        keep = dist < max(0.15, float(np.percentile(dist, 80)))
        if keep.sum() > 100:
            pts = pts[keep]
    c = pts.mean(0)
    q = pts - c
    _, vecs = np.linalg.eigh(q.T @ q)
    n = vecs[:, 0]
    if n[1] < 0 and abs(n[1]) > 0.4:
        n = -n
    d = float(np.dot(n, c))
    rms = float(np.sqrt(np.mean((q @ n) ** 2)))
    return n, d, rms, int(len(pts))


n_roof_slate, d_roof_slate, rms_rs, cnt_rs = fit_plane_in_poly([(0.525, 0.495), (0.615, 0.482), (0.635, 0.565), (0.555, 0.610)])
n_roof_tin, d_roof_tin, rms_rt, cnt_rt = fit_plane_in_poly([(0.615, 0.478), (0.678, 0.465), (0.720, 0.555), (0.655, 0.575)])
n_roof_shed, d_roof_shed, rms_sh, cnt_sh = fit_plane_in_poly([(0.625, 0.595), (0.725, 0.565), (0.790, 0.600), (0.695, 0.642)])
n_gable, d_gable, rms_gb, cnt_gb = fit_plane_in_poly([(0.465, 0.595), (0.506, 0.525), (0.548, 0.625), (0.548, 0.725), (0.465, 0.695)])
n_front, d_front, rms_fr, cnt_fr = fit_plane_in_poly([(0.562, 0.635), (0.690, 0.655), (0.690, 0.750), (0.562, 0.735)])
n_right, d_right, rms_rg, cnt_rg = fit_plane_in_poly([(0.705, 0.652), (0.790, 0.615), (0.790, 0.705), (0.705, 0.745)])

for nm, n, rms, cnt in [
    ("roof_slate", n_roof_slate, rms_rs, cnt_rs),
    ("roof_tin", n_roof_tin, rms_rt, cnt_rt),
    ("roof_shed", n_roof_shed, rms_sh, cnt_sh),
    ("gable_L", n_gable, rms_gb, cnt_gb),
    ("front_wall", n_front, rms_fr, cnt_fr),
    ("right_wall", n_right, rms_rg, cnt_rg),
]:
    nw = R_c2w @ n
    print(f"PLANE {nm:12s}: n_cam={np.round(n, 3)} n_world={np.round(nw, 3)} rms={rms:.3f}m ({cnt} pts)")

# 4. Smooth 3D Hillside Topography DEM (0.25 m grid over X=[-18, 16], Y_fwd=[2, 40])
ground_mask = M.copy()
excl_polys = [
    [(0.00, 0.00), (0.088, 0.00), (0.088, 0.70), (0.00, 0.70)],
    [(0.082, 0.00), (0.175, 0.00), (0.175, 0.73), (0.082, 0.73)],
    [(0.240, 0.00), (0.315, 0.00), (0.315, 0.80), (0.240, 0.80)],
    [(0.300, 0.00), (0.362, 0.00), (0.362, 0.76), (0.300, 0.76)],
    [(0.422, 0.34), (0.442, 0.34), (0.442, 0.74), (0.422, 0.74)],
    [(0.450, 0.58), (0.495, 0.43), (0.525, 0.43), (0.685, 0.45), (0.812, 0.595), (0.805, 0.72), (0.695, 0.775), (0.555, 0.750), (0.452, 0.715)],
    [(0.765, 0.72), (0.855, 0.60), (0.925, 0.74), (0.910, 0.91), (0.775, 0.91)],
    [(0.0, 0.0), (1.0, 0.0), (1.0, 0.56), (0.0, 0.56)],
]
excl = np.zeros((H, W), np.uint8)
for poly in excl_polys:
    cv2.fillPoly(excl, [np.array([[int(u * W), int(v * H)] for u, v in poly], np.int32)], 255)
ground_mask &= excl == 0
Nw = np.einsum("ij,hwj->hwi", R_c2w, N)
ground_mask &= (Nw[..., 2] > 0.35) & (D < 45.0)

g_pts_cam = P[ground_mask][::4]
g_pts_w = (R_c2w @ g_pts_cam.T).T
print(f"Ground DEM samples: {len(g_pts_w)}, X=[{g_pts_w[:,0].min():.1f},{g_pts_w[:,0].max():.1f}], Y=[{g_pts_w[:,1].min():.1f},{g_pts_w[:,1].max():.1f}], Z=[{g_pts_w[:,2].min():.1f},{g_pts_w[:,2].max():.1f}]")

X0, X1, DX = -18.0, 16.0, 0.25
Y0, Y1, DY = 2.0, 40.0, 0.25
NX, NY = int(round((X1 - X0) / DX)), int(round((Y1 - Y0) / DY))
dem_sum = np.zeros((NY, NX), np.float64)
dem_cnt = np.zeros((NY, NX), np.int32)
ix = np.floor((g_pts_w[:, 0] - X0) / DX).astype(np.int32)
iy = np.floor((g_pts_w[:, 1] - Y0) / DY).astype(np.int32)
inb = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
np.add.at(dem_sum, (iy[inb], ix[inb]), g_pts_w[inb, 2])
np.add.at(dem_cnt, (iy[inb], ix[inb]), 1)
known = dem_cnt > 0
dem = np.zeros((NY, NX), np.float32)
dem[known] = (dem_sum[known] / dem_cnt[known]).astype(np.float32)

cottage_bases_cam = np.array([
    sample_xyz(0.460, 0.715, 5, 50),
    sample_xyz(0.556, 0.742, 5, 50),
    sample_xyz(0.696, 0.768, 5, 50),
    sample_xyz(0.796, 0.710, 5, 50),
])
cottage_bases_w = (R_c2w @ cottage_bases_cam.T).T
pad_z = float(np.median(cottage_bases_w[:, 2]))
print(f"Cottage clearing pad elevation (world Z): {pad_z:.3f} m (corners: {np.round(cottage_bases_w[:,2], 2)})")

# Multi-scale normalized convolution init + 250 Jacobi harmonic fill keeping measured terrain pinned
num = dem.copy()
den = known.astype(np.float32)
for sig in (1.5, 4.0, 12.0, 32.0):
    bn = cv2.GaussianBlur(num, (0, 0), sig)
    bd = cv2.GaussianBlur(den, (0, 0), sig)
    miss = den < 0.05
    num[miss] = bn[miss] / np.maximum(bd[miss], 1e-6)
    den[miss] = np.minimum(bd[miss] * 10.0, 1.0)
filled = np.where(known, dem, num / np.maximum(den, 1e-6))
for _ in range(250):
    avg = 0.25 * (np.roll(filled, 1, 0) + np.roll(filled, -1, 0) + np.roll(filled, 1, 1) + np.roll(filled, -1, 1))
    avg[0, :] = filled[1, :]
    avg[-1, :] = filled[-2, :]
    avg[:, 0] = filled[:, 1]
    avg[:, -1] = filled[:, -2]
    filled = np.where(known, dem, avg)
dem_smooth = cv2.GaussianBlur(filled, (0, 0), 1.1)

# 5. Muddy forestry track 3D spline
track_uvs = [
    (0.030, 0.672), (0.080, 0.668), (0.140, 0.658), (0.195, 0.638),
    (0.245, 0.616), (0.315, 0.602), (0.365, 0.620), (0.405, 0.642),
]
track_pts_cam, track_pts_w = [], []
for u, v in track_uvs:
    p = sample_xyz(u, v, rad=6, pct=50)
    if p is not None and p[2] > 12.0:
        pw = R_c2w @ p
        track_pts_cam.append([round(float(x), 3) for x in p])
        track_pts_w.append([round(float(x), 3) for x in pw])
print(f"Track 3D spline ({len(track_pts_w)} pts):", track_pts_w)

np.savez_compressed(
    out_dir / "site_dem.npz",
    dem_z=dem_smooth.astype(np.float32),
    known_mask=known,
    origin_xy=np.array([X0, Y0], np.float32),
    cell_m=np.float32(DX),
    R_c2w=R_c2w.astype(np.float32),
    K=K.astype(np.float32),
)

site_json = {
    "camera": {
        "fx": fx, "fy": fy, "cx": cx, "cy": cy,
        "pitch_deg": round(cam_pitch_deg, 2),
        "roll_deg": round(cam_roll_deg, 2),
        "R_c2w": np.round(R_c2w, 6).tolist(),
        "up_cam": np.round(w_z, 6).tolist(),
    },
    "dem": {
        "file": "site_dem.npz",
        "origin_xy_m": [X0, Y0],
        "extent_xy_m": [X1 - X0, Y1 - Y0],
        "dims": [NX, NY],
        "cell_m": DX,
        "cottage_pad_z_w": round(pad_z, 3),
        "known_coverage": round(float(known.mean()), 3),
    },
    "cylinders": cylinders,
    "sapling": {
        "base_cam": [round(float(x), 3) for x in sample_xyz(0.848, 0.920, 6, 40)],
        "tip_cam": [round(float(x), 3) for x in sample_xyz(0.855, 0.620, 6, 30)],
        "radius_m": 0.95,
    },
    "cottage": {
        "chimney_flue_cam": [round(float(x), 3) for x in sample_xyz(0.511, 0.443, 4, 40)],
        "door_transom_cam": [round(float(x), 3) for x in sample_xyz(0.630, 0.625, 4, 50)],
        "gable_peak_cam": [round(float(x), 3) for x in sample_xyz(0.506, 0.495, 5, 45)],
        "ridge_right_cam": [round(float(x), 3) for x in sample_xyz(0.678, 0.465, 5, 45)],
        "base_corners_cam": np.round(cottage_bases_cam, 3).tolist(),
        "base_corners_w": np.round(cottage_bases_w, 3).tolist(),
        "planes": {
            "roof_slate": {"n_cam": np.round(n_roof_slate, 4).tolist(), "d": round(d_roof_slate, 4), "rms_m": round(rms_rs, 3)},
            "roof_tin": {"n_cam": np.round(n_roof_tin, 4).tolist(), "d": round(d_roof_tin, 4), "rms_m": round(rms_rt, 3)},
            "roof_shed": {"n_cam": np.round(n_roof_shed, 4).tolist(), "d": round(d_roof_shed, 4), "rms_m": round(rms_sh, 3)},
            "gable_L": {"n_cam": np.round(n_gable, 4).tolist(), "d": round(d_gable, 4), "rms_m": round(rms_gb, 3)},
            "front_wall": {"n_cam": np.round(n_front, 4).tolist(), "d": round(d_front, 4), "rms_m": round(rms_fr, 3)},
            "right_wall": {"n_cam": np.round(n_right, 4).tolist(), "d": round(d_right, 4), "rms_m": round(rms_rg, 3)},
        },
    },
    "track_spline": {
        "pts_cam": track_pts_cam,
        "pts_w": track_pts_w,
        "width_m": 2.6,
    },
}
(out_dir / "site_layout.json").write_text(json.dumps(site_json, indent=2))

# 6. Render Verification Overlays
plate_vis = cv2.imread(str(sd / "plate/plate.jpg"))
Hp, Wp = plate_vis.shape[:2]
R_w2c = R_c2w.T


def p_w2px(pw):
    pc = R_w2c @ np.asarray(pw, np.float64)
    if pc[2] <= 0.5:
        return None
    u = fx * pc[0] / pc[2] + cx
    v = -fy * pc[1] / pc[2] + cy
    return (int(round(u * Wp)), int(round(v * Hp)))


for x_m in np.arange(-14.0, 12.1, 1.5):
    pts = []
    for y_m in np.arange(3.5, 32.0, 0.5):
        ix_ = int(round((x_m - X0) / DX))
        iy_ = int(round((y_m - Y0) / DY))
        if 0 <= ix_ < NX and 0 <= iy_ < NY:
            p2 = p_w2px([x_m, y_m, float(dem_smooth[iy_, ix_])])
            if p2 and -200 < p2[0] < Wp + 200 and -200 < p2[1] < Hp + 200:
                pts.append(p2)
    if len(pts) >= 2:
        cv2.polylines(plate_vis, [np.array(pts, np.int32)], False, (255, 210, 60), 1, cv2.LINE_AA)

for y_m in np.arange(4.0, 30.1, 2.0):
    pts = []
    for x_m in np.arange(-14.0, 12.0, 0.5):
        ix_ = int(round((x_m - X0) / DX))
        iy_ = int(round((y_m - Y0) / DY))
        if 0 <= ix_ < NX and 0 <= iy_ < NY:
            p2 = p_w2px([x_m, y_m, float(dem_smooth[iy_, ix_])])
            if p2 and -200 < p2[0] < Wp + 200 and -200 < p2[1] < Hp + 200:
                pts.append(p2)
    if len(pts) >= 2:
        cv2.polylines(plate_vis, [np.array(pts, np.int32)], False, (255, 210, 60), 1, cv2.LINE_AA)

if len(track_pts_w) >= 2:
    t_px = [p for p in (p_w2px(p) for p in track_pts_w) if p]
    cv2.polylines(plate_vis, [np.array(t_px, np.int32)], False, (255, 60, 255), 3, cv2.LINE_AA)
    for p in t_px:
        cv2.circle(plate_vis, p, 5, (255, 180, 255), -1)

for c in cylinders:
    pb = np.array(c["base_cam"])
    pt = np.array(c["top_cam"])
    rb, rt = c["radius_base_m"], c["radius_top_m"]
    for sgn in (-1, 0, 1):
        a = pb + np.array([sgn * rb, 0, 0])
        b = pt + np.array([sgn * rt, 0, 0])
        pa = (int((fx * a[0] / a[2] + cx) * Wp), int((-fy * a[1] / a[2] + cy) * Hp))
        pb2 = (int((fx * b[0] / b[2] + cx) * Wp), int((-fy * b[1] / b[2] + cy) * Hp))
        cv2.line(plate_vis, pa, pb2, (255, 255, 0) if sgn == 0 else (0, 255, 180), 2, cv2.LINE_AA)

for lbl, pc, col in [
    ("FLUE", site_json["cottage"]["chimney_flue_cam"], (0, 80, 255)),
    ("DOOR_WIN", site_json["cottage"]["door_transom_cam"], (0, 200, 255)),
    ("GABLE", site_json["cottage"]["gable_peak_cam"], (0, 255, 80)),
    ("RIDGE_R", site_json["cottage"]["ridge_right_cam"], (0, 255, 80)),
]:
    px = (int((fx * pc[0] / pc[2] + cx) * Wp), int((-fy * pc[1] / pc[2] + cy) * Hp))
    cv2.circle(plate_vis, px, 8, col, 3)
    cv2.putText(plate_vis, lbl, (px[0] + 10, px[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)

cv2.imwrite(str(out_dir / "verify_overlay.jpg"), cv2.resize(plate_vis, (1600, 893), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])

# Top-Down Metric Topographic Contour Map
S = 6
z_min, z_max = -5.5, 0.5
z_norm = np.clip((dem_smooth - z_min) / (z_max - z_min), 0, 1)
topo = cv2.applyColorMap((z_norm * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
topo = cv2.resize(topo[::-1], (NX * S, NY * S), interpolation=cv2.INTER_LINEAR)
dem_up = cv2.resize(dem_smooth[::-1], (NX * S, NY * S), interpolation=cv2.INTER_LINEAR)
for lv in np.arange(-5.0, 3.0, 0.5):
    c_mask = (dem_up >= lv).astype(np.uint8)
    edges = cv2.Canny(c_mask * 255, 50, 150)
    topo[edges > 0] = (30, 30, 30) if abs(lv - round(lv)) > 0.1 else (0, 0, 0)


def w2map(wx, wy):
    return (int(round((wx - X0) / DX * S)), int(round((NY - 1 - (wy - Y0) / DY) * S)))


for ux in (0.0, 0.5, 1.0):
    r_c = ray_at(ux, 0.5)
    r_w = R_c2w @ (r_c * 34.0)
    cv2.line(topo, w2map(0.0, 2.0), w2map(r_w[0], r_w[1]), (255, 255, 255), 1 if ux == 0.5 else 2, cv2.LINE_AA)

cb_px = [w2map(p[0], p[1]) for p in cottage_bases_w]
cv2.polylines(topo, [np.array(cb_px, np.int32)], True, (0, 0, 220), 3, cv2.LINE_AA)
cv2.putText(topo, "COTTAGE+WORKSHOP", cb_px[0], cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 220), 2)

tr_px = [w2map(p[0], p[1]) for p in track_pts_w]
cv2.polylines(topo, [np.array(tr_px, np.int32)], False, (255, 0, 255), 4, cv2.LINE_AA)
if tr_px:
    cv2.putText(topo, "MUDDY TRACK (DEFENDER)", (tr_px[1][0], tr_px[1][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

for c in cylinders:
    pw = R_c2w @ np.array(c["base_cam"])
    pt = w2map(pw[0], pw[1])
    rad_px = max(4, int(round(c["radius_base_m"] / DX * S)))
    col = (0, 255, 255) if "pole" in c["name"] else (0, 80, 0)
    cv2.circle(topo, pt, rad_px, col, -1)
    cv2.circle(topo, pt, rad_px, (255, 255, 255), 1)
    cv2.putText(topo, c["name"].split("_")[0] + "_" + c["name"].split("_")[-1], (pt[0] + 6, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

sap_w = R_c2w @ np.array(site_json["sapling"]["base_cam"])
cv2.circle(topo, w2map(sap_w[0], sap_w[1]), int(0.95 / DX * S), (40, 220, 40), 2)
cv2.putText(topo, "SAPLING", w2map(sap_w[0] - 1.2, sap_w[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 220, 40), 1)

cv2.imwrite(str(out_dir / "verify_topdown.jpg"), topo, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("DONE: verify_overlay.jpg, verify_topdown.jpg, site_dem.npz, site_layout.json")
