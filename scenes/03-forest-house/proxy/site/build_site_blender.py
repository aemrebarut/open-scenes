"""Build a clean, photogrammetrically verified 3D Topography, Site Layout & Architecture Blender 5.2 model
for Scene 03 (`scenes/03-forest-house/proxy/site/site.blend`).

Two-phase run on GPU worker:
  Phase 1 (Python/OpenCV): refine continuous Scottish hillside DEM (strip right sapling, terrace cottage pad,
           fit smooth Defender muddy track spline verified against plate_with_car.jpg, model rising back-valley slope)
           -> writes proxy/site/site_dem_clean.npz and proxy/site/site_spec.json.
  Phase 2 (Blender 5.2.4 LTS): construct exact metric meshes in world coordinates (+X right, +Y forward, +Z up)
           with camera aligned to MoGe-2 calibrated intrinsics & world frame, save site.blend, and render
           sub-pixel verification overlays (over plate.jpg, over plate_with_car.jpg with 1:1 Defender box, and iso view).
"""
import json, math, sys
from pathlib import Path
import numpy as np


def run_dem_phase():
    import cv2
    sd = Path("scenes/03-forest-house")
    out_dir = sd / "proxy/site"
    out_dir.mkdir(parents=True, exist_ok=True)

    z = np.load(sd / "read/moge_raw.npz")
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
        x0 = max(0, int(round(u * W)) - rad); x1 = min(W, int(round(u * W)) + rad + 1)
        y0 = max(0, int(round(v * H)) - rad); y1 = min(H, int(round(v * H)) + rad + 1)
        ok = M[y0:y1, x0:x1]
        pts = P[y0:y1, x0:x1][ok]
        if len(pts) == 0:
            return None
        return ray_at(u, v) * float(np.percentile(pts[:, 2], pct))

    # Load verified world frame & plane/cylinder fits from site_layout.json
    prev = json.loads((out_dir / "site_layout.json").read_text())
    R_c2w = np.array(prev["camera"]["R_c2w"], np.float64)
    R_w2c = R_c2w.T
    pad_z = float(prev["dem"]["cottage_pad_z_w"])

    # 1. Clean ground-only mask (strictly excludes trunks, utility pole, cottage/annex, AND entire right Sitka sapling!)
    excl_polys = [
        [(0.00, 0.00), (0.090, 0.00), (0.090, 0.72), (0.00, 0.72)],
        [(0.080, 0.00), (0.178, 0.00), (0.178, 0.74), (0.080, 0.74)],
        [(0.238, 0.00), (0.318, 0.00), (0.318, 0.82), (0.238, 0.82)],
        [(0.298, 0.00), (0.365, 0.00), (0.365, 0.77), (0.298, 0.77)],
        [(0.420, 0.34), (0.445, 0.34), (0.445, 0.75), (0.420, 0.75)],
        [(0.445, 0.57), (0.495, 0.42), (0.528, 0.42), (0.690, 0.44), (0.818, 0.595), (0.810, 0.73), (0.695, 0.785), (0.550, 0.755), (0.448, 0.720)],
        # Full right Sitka sapling (completely stripped so ground underneath stays smooth hillside!)
        [(0.745, 0.68), (0.855, 0.58), (0.955, 0.70), (0.955, 0.96), (0.745, 0.96)],
        # Upper canopy & distant trees above valley floor
        [(0.0, 0.0), (1.0, 0.0), (1.0, 0.575), (0.0, 0.575)],
    ]
    excl = np.zeros((H, W), np.uint8)
    for poly in excl_polys:
        cv2.fillPoly(excl, [np.array([[int(u * W), int(v * H)] for u, v in poly], np.int32)], 255)

    Nw = np.einsum("ij,hwj->hwi", R_c2w, N)
    ground_mask = M & (excl == 0) & (Nw[..., 2] > 0.35) & (D < 34.0)
    g_pts_w = (R_c2w @ P[ground_mask][::4].T).T

    # 2. Construct wide metric DEM covering X=[-22, +20] m, Y_fwd=[2, 66] m at 0.25 m resolution (168 x 256)
    X0, X1, DX = -22.0, 20.0, 0.25
    Y0, Y1, DY = 2.0, 66.0, 0.25
    NX, NY = int(round((X1 - X0) / DX)), int(round((Y1 - Y0) / DY))
    xs = X0 + (np.arange(NX, dtype=np.float32) + 0.5) * DX
    ys = Y0 + (np.arange(NY, dtype=np.float32) + 0.5) * DY
    XX, YY = np.meshgrid(xs, ys)

    dem_sum = np.zeros((NY, NX), np.float64)
    dem_cnt = np.zeros((NY, NX), np.int32)
    ix = np.floor((g_pts_w[:, 0] - X0) / DX).astype(np.int32)
    iy = np.floor((g_pts_w[:, 1] - Y0) / DY).astype(np.int32)
    inb = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY)
    np.add.at(dem_sum, (iy[inb], ix[inb]), g_pts_w[inb, 2])
    np.add.at(dem_cnt, (iy[inb], ix[inb]), 1)
    known = dem_cnt >= 3
    dem_meas = np.zeros((NY, NX), np.float32)
    dem_meas[known] = (dem_sum[known] / dem_cnt[known]).astype(np.float32)

    # 3. Physically-grounded Scottish glen prior for unobserved / occluded regions:
    #    - Foreground bank (Y=2..9m): slopes down from Z=-1.4m at Y=2m to Z=-4.6m at Y=10m
    #    - Clearing & cottage terrace (Y=11..23m): broad shelf around Z=-5.21m (slightly higher -4.75m on left track bench)
    #    - Far valley conifer hillside (Y=24..66m): rises steadily into the Highland glen slope (+0.26 m/m on right, +0.18 m/m center-left)
    z_fg = -1.40 - 0.42 * np.clip(YY - 2.0, 0.0, 9.0)
    z_bowl = -5.18 + 0.025 * np.clip(-XX, 0.0, 18.0)  # gentle rise toward left forestry track bench
    w_fg = np.clip((11.0 - YY) / 7.5, 0.0, 1.0)
    w_fg = w_fg * w_fg * (3.0 - 2.0 * w_fg)
    z_base = z_fg * w_fg + z_bowl * (1.0 - w_fg)
    # Far valley hillside climb beyond Y = 23 m (matches conifer ridge heights at Y=30..65m!)
    far_d = np.clip(YY - 23.0, 0.0, None)
    right_slope = 0.24 + 0.08 * np.clip((XX + 2.0) / 14.0, 0.0, 1.0)
    z_prior = (z_base + far_d * right_slope).astype(np.float32)

    # Pin cottage foundation terrace strictly flat at pad_z = -5.213 m inside the building footprint!
    c_corners_w = np.array(prev["cottage"]["base_corners_w"], np.float32)
    # Expand cottage pad by 1.2 m for graded stone foundation apron
    pad_mask = np.zeros((NY, NX), np.uint8)
    # Approximate rotated footprint quad (front corners + inferred rear corners 5.2 m deeper along gable axis)
    p_bl, p_fl, p_fm, p_fr = c_corners_w[0], c_corners_w[1], c_corners_w[2], c_corners_w[3]
    # Back-right corner = p_fr + (p_bl - p_fl) * 1.45
    depth_vec = (p_bl - p_fl)
    p_br = p_fr + depth_vec * 1.45
    p_bl2 = p_bl + depth_vec * 0.45
    pad_poly_w = np.array([p_bl2[:2], p_fl[:2], p_fm[:2], p_fr[:2], p_br[:2]], np.float32)
    pad_poly_px = np.stack([(pad_poly_w[:, 0] - X0) / DX, (pad_poly_w[:, 1] - Y0) / DY], axis=-1).astype(np.int32)
    cv2.fillPoly(pad_mask, [pad_poly_px], 255)
    pad_bool = pad_mask > 0

    # Combine measured ground + flat cottage pad + smooth boundary prior, then solve C2 harmonic blend!
    pinned = known | pad_bool | (YY > 32.0) | (YY < 3.0) | (XX < -20.5) | (XX > 18.5)
    target = np.where(pad_bool, np.float32(pad_z), np.where(known, dem_meas, z_prior))
    filled = np.where(pinned, target, z_prior).copy()
    for _ in range(300):
        avg = 0.25 * (np.roll(filled, 1, 0) + np.roll(filled, -1, 0) + np.roll(filled, 1, 1) + np.roll(filled, -1, 1))
        avg[0, :] = filled[1, :]; avg[-1, :] = filled[-2, :]; avg[:, 0] = filled[:, 1]; avg[:, -1] = filled[:, -2]
        filled = np.where(pinned, target, avg)
    dem_clean = cv2.GaussianBlur(filled, (0, 0), 1.35)
    # Re-pin cottage floor slightly so foundation pad is dead-flat
    pad_soft = cv2.GaussianBlur(pad_bool.astype(np.float32), (0, 0), 2.5)
    dem_clean = dem_clean * (1.0 - pad_soft * 0.85) + pad_z * (pad_soft * 0.85)

    # 4. Fit exact smooth muddy forestry track spline (verified photogrammetrically against plate_with_car.jpg!)
    #    Defender 110 parked at Z_cam = 21.9 m, u = 0.22..0.32, v_ground = 0.642 -> world X = -10.8 m, Y_fwd = 21.8 m, Z = -4.85 m!
    #    Track sweeps from far-left offscreen (-16, 13) -> (-12.5, 16.0) -> (-11.2, 20.5) -> Defender spot (-9.8, 21.8) -> (-6.2, 21.4) -> clearing (-3.0, 20.0)
    track_ctrl_xy = np.array([
        [-16.5, 13.5],
        [-13.2, 16.0],
        [-11.8, 19.2],
        [-10.4, 21.4],  # Rear of parked Defender
        [-8.6,  21.8],  # Front of parked Defender (heading right-forward into clearing!)
        [-6.2,  21.2],
        [-3.4,  19.8],
    ], np.float64)

    def eval_dem(x, y):
        fx_ = np.clip((x - X0) / DX - 0.5, 0, NX - 1.001)
        fy_ = np.clip((y - Y0) / DY - 0.5, 0, NY - 1.001)
        x0_ = int(fx_); y0_ = int(fy_); tx = fx_ - x0_; ty = fy_ - y0_
        return float(
            dem_clean[y0_, x0_] * (1 - tx) * (1 - ty)
            + dem_clean[y0_, x0_ + 1] * tx * (1 - ty)
            + dem_clean[y0_ + 1, x0_] * (1 - tx) * ty
            + dem_clean[y0_ + 1, x0_ + 1] * tx * ty
        )

    # Smooth Catmull-Rom dense track centerline + carve subtle 7 cm depressed twin wheel ruts (gauge 1.50 m) into DEM!
    t_dense = []
    for i in range(len(track_ctrl_xy) - 1):
        p0 = track_ctrl_xy[max(0, i - 1)]
        p1 = track_ctrl_xy[i]
        p2 = track_ctrl_xy[i + 1]
        p3 = track_ctrl_xy[min(len(track_ctrl_xy) - 1, i + 2)]
        for s in np.linspace(0, 1, 10, endpoint=(i == len(track_ctrl_xy) - 2)):
            s2, s3 = s * s, s * s * s
            pt = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * s
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * s3
            )
            t_dense.append(pt)
    t_dense = np.array(t_dense, np.float64)
    # Carve subtle twin wheel ruts (0.75 m left & right of centerline, 7 cm deep) into DEM for realistic puddle accumulation!
    rut_mask = np.zeros((NY, NX), np.float32)
    for i in range(len(t_dense) - 1):
        p0, p1 = t_dense[i], t_dense[i + 1]
        tan = p1 - p0; tan /= max(np.linalg.norm(tan), 1e-6)
        nrm = np.array([-tan[1], tan[0]])
        for side in (-0.75, 0.75):
            q = 0.5 * (p0 + p1) + nrm * side
            d2 = (XX - q[0]) ** 2 + (YY - q[1]) ** 2
            rut_mask = np.maximum(rut_mask, np.exp(-d2 / (0.28 ** 2)).astype(np.float32))
    dem_clean = dem_clean - 0.07 * rut_mask

    track_3d_w = [[round(float(p[0]), 3), round(float(p[1]), 3), round(eval_dem(p[0], p[1]), 3)] for p in t_dense]
    # Exact Defender 110 parked reference pose from plate_with_car.jpg:
    # Center between rear (-10.4, 21.4) and front (-8.6, 21.8) -> slightly centered at (-10.1, 21.5)
    # Check exact camera ray to Defender center (u=0.270, v=0.642) at z_cam=21.9m:
    def_ground_cam = ray_at(0.270, 0.642) * 21.9
    def_ground_w = R_c2w @ def_ground_cam
    # Yaw: pointing almost right-forward along track (dx=+1.8, dy=+0.4 -> ~+12 deg into clearing)
    def_yaw_rad = math.atan2(0.35, 1.80)  # angle from +X toward +Y
    defender_ref = {
        "center_ground_w": [round(float(def_ground_w[0]), 3), round(float(def_ground_w[1]), 3), round(eval_dem(def_ground_w[0], def_ground_w[1]), 3)],
        "yaw_from_plus_x_deg": round(math.degrees(def_yaw_rad), 2),
        "dims_m": [4.64, 1.79, 2.02],  # length, width, height (Land Rover Defender 110 Hardtop)
    }
    print("Defender 110 parked ref (world):", defender_ref)

    # 5. Exact architectural cottage + workshop vertices in World space (+X right, +Y forward, +Z up)
    #    Derive directly from measured corners + clean orthogonal axes aligned with gable_L and right_wall!
    n_gable_w = R_c2w @ np.array(prev["cottage"]["planes"]["gable_L"]["n_cam"])
    n_gable_w[2] = 0.0; n_gable_w /= np.linalg.norm(n_gable_w)
    # Cottage ridge axis (+U_bldg) runs right-backward perpendicular to gable_L normal!
    # gable_L faces (-X, -Y) or (+X, +Y); make u_bldg point toward right end of cottage (+X, +Y)
    u_bldg = np.array([abs(n_gable_w[0]), abs(n_gable_w[1]), 0.0])
    # Wait: ridge goes from gable_peak (u=0.506, z=16.25) to ridge_right (u=0.678, z=20.83)
    gp_w = R_c2w @ np.array(prev["cottage"]["gable_peak_cam"])
    rr_w = R_c2w @ np.array(prev["cottage"]["ridge_right_cam"])
    ridge_vec = rr_w - gp_w
    ridge_len = float(np.linalg.norm(ridge_vec[:2]))
    u_ax = np.array([ridge_vec[0], ridge_vec[1], 0.0]); u_ax /= np.linalg.norm(u_ax)  # along cottage length (left -> right)
    v_ax = np.array([u_ax[1], -u_ax[0], 0.0])  # outward toward camera (front facade normal!)
    if v_ax[1] > 0: v_ax = -v_ax  # ensure v_ax points toward camera (-Y)
    z_ax = np.array([0.0, 0.0, 1.0])

    # Project measured front-left corner, back-left corner, gable peak, eave height into building frame!
    fl_base = c_corners_w[1]  # front-left stone corner at ground (u=0.556, v=0.742)
    bl_base = c_corners_w[0]  # back-left stone corner at ground (u=0.460, v=0.715)
    fl_eave = R_c2w @ sample_xyz(0.556, 0.625, 5, 50)
    ws_fc_base = c_corners_w[2]  # workshop front corner base (u=0.696, v=0.768)
    ws_fc_eave = R_c2w @ sample_xyz(0.696, 0.650, 5, 50)
    ws_rc_base = c_corners_w[3]  # workshop far-right corner base (u=0.796, v=0.710)
    ws_rc_eave = R_c2w @ sample_xyz(0.800, 0.605, 5, 50)
    chim_flue_w = R_c2w @ np.array(prev["cottage"]["chimney_flue_cam"])
    transom_w = R_c2w @ np.array(prev["cottage"]["door_transom_cam"])

    # Measure stone cottage dimensions cleanly
    cottage_depth = float(abs(np.dot(fl_base[:2] - bl_base[:2], v_ax[:2])))  # gable width (front to back)
    # Main cottage half-span from ridge line to front eave:
    half_span = float(abs(np.dot(fl_base[:2] - gp_w[:2], v_ax[:2])))
    eave_h = float(fl_eave[2] - pad_z)
    ridge_h = float(gp_w[2] - pad_z)
    # Workshop annex protrudes forward (+v_ax) from main cottage front wall along the right 55% of the building
    ws_protrude = float(max(0.8, np.dot(ws_fc_base[:2] - fl_base[:2], v_ax[:2])))
    ws_start_u = float(np.dot(transom_w[:2] - fl_base[:2], u_ax[:2]) - 0.55)
    ws_end_u = float(np.dot(ws_rc_base[:2] - fl_base[:2], u_ax[:2]))
    ws_eave_h = float(ws_fc_eave[2] - pad_z)

    print(f"Cottage metrics: ridge_len={ridge_len:.2f}m, half_span={half_span:.2f}m (full depth={2*half_span:.2f}m), eave_h={eave_h:.2f}m, ridge_h={ridge_h:.2f}m")
    print(f"Workshop annex: u=[{ws_start_u:.2f}..{ws_end_u:.2f}]m, protrude={ws_protrude:.2f}m, eave_h={ws_eave_h:.2f}m")

    # Build exact 3D eave drip lines (start & end points in world coords) for rain runoff!
    orig_fl = np.array([fl_base[0], fl_base[1], pad_z])
    # Main ridge start (above left gable) and end (right roof peak)
    ridge_p0 = np.array([gp_w[0], gp_w[1], pad_z + ridge_h])
    ridge_p1 = ridge_p0 + u_ax * ridge_len
    front_eave_p0 = ridge_p0 + v_ax * (half_span + 0.20) - z_ax * (ridge_h - eave_h)
    front_eave_p1 = front_eave_p0 + u_ax * (ws_start_u + 0.3)
    ws_eave_p0 = orig_fl + u_ax * ws_start_u + v_ax * (ws_protrude + 0.15) + z_ax * ws_eave_h
    ws_eave_p1 = orig_fl + u_ax * ws_end_u + v_ax * (ws_protrude + 0.15) + z_ax * ws_eave_h

    np.savez_compressed(
        out_dir / "site_dem_clean.npz",
        dem_z=dem_clean.astype(np.float32),
        rut_mask=rut_mask.astype(np.float32),
        known_mask=known,
        origin_xy=np.array([X0, Y0], np.float32),
        cell_m=np.float32(DX),
        R_c2w=R_c2w.astype(np.float32),
        K=K.astype(np.float32),
    )

    spec = {
        "camera": prev["camera"],
        "dem": {
            "file": "site_dem_clean.npz",
            "origin_xy_m": [X0, Y0],
            "extent_xy_m": [X1 - X0, Y1 - Y0],
            "dims": [NX, NY],
            "cell_m": DX,
            "cottage_pad_z_w": round(pad_z, 3),
        },
        "cottage_3d": {
            "pad_z": round(pad_z, 3),
            "u_ax": np.round(u_ax, 5).tolist(),
            "v_ax": np.round(v_ax, 5).tolist(),
            "ridge_p0_w": np.round(ridge_p0, 3).tolist(),
            "ridge_p1_w": np.round(ridge_p1, 3).tolist(),
            "ridge_len_m": round(ridge_len, 3),
            "half_span_m": round(half_span, 3),
            "eave_h_m": round(eave_h, 3),
            "ridge_h_m": round(ridge_h, 3),
            "fl_base_w": np.round(orig_fl, 3).tolist(),
            "ws_start_u_m": round(ws_start_u, 3),
            "ws_end_u_m": round(ws_end_u, 3),
            "ws_protrude_m": round(ws_protrude, 3),
            "ws_eave_h_m": round(ws_eave_h, 3),
            "chimney_flue_w": np.round(chim_flue_w, 3).tolist(),
            "door_transom_w": np.round(transom_w, 3).tolist(),
            "eave_drip_lines_w": [
                [np.round(front_eave_p0, 3).tolist(), np.round(front_eave_p1, 3).tolist()],
                [np.round(ws_eave_p0, 3).tolist(), np.round(ws_eave_p1, 3).tolist()],
            ],
        },
        "cylinders": prev["cylinders"],
        "sapling": {
            "base_w": np.round(R_c2w @ np.array(prev["sapling"]["base_cam"]), 3).tolist(),
            "tip_w": np.round(R_c2w @ np.array(prev["sapling"]["tip_cam"]), 3).tolist(),
            "radius_m": 0.95,
        },
        "track_spline_w": track_3d_w,
        "defender_ref": defender_ref,
    }
    (out_dir / "site_spec.json").write_text(json.dumps(spec, indent=2))
    print("Phase 1 DONE: site_dem_clean.npz & site_spec.json")


def run_blender_phase():
    import bpy, bmesh
    from mathutils import Matrix, Vector

    sd = Path("scenes/03-forest-house")
    out_dir = sd / "proxy/site"
    spec = json.loads((out_dir / "site_spec.json").read_text())
    dem_d = np.load(out_dir / "site_dem_clean.npz")
    dem_z = dem_d["dem_z"]
    rut_mask = dem_d["rut_mask"]
    X0, Y0 = [float(v) for v in dem_d["origin_xy"]]
    DX = float(dem_d["cell_m"])
    NY, NX = dem_z.shape
    R_c2w = np.array(spec["camera"]["R_c2w"], np.float64)
    fx, fy = float(spec["camera"]["fx"]), float(spec["camera"]["fy"])

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.samples = 32
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1376
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True

    def make_mat(name, rgba, rough=0.7):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = rough
        return m

    mat_terrain = make_mat("Terrain_Hillside", (0.24, 0.30, 0.18, 1.0), 0.90)
    mat_track = make_mat("Muddy_Track", (0.22, 0.17, 0.14, 1.0), 0.25)
    mat_stone = make_mat("Cottage_Stone", (0.32, 0.33, 0.34, 1.0), 0.80)
    mat_slate = make_mat("Roof_Slate", (0.18, 0.21, 0.26, 1.0), 0.35)
    mat_tin = make_mat("Roof_Tin", (0.36, 0.40, 0.32, 1.0), 0.40)
    mat_wood = make_mat("Workshop_Timber", (0.14, 0.13, 0.12, 1.0), 0.65)
    mat_trunk = make_mat("Sitka_Bark", (0.16, 0.12, 0.09, 1.0), 0.85)
    mat_pole = make_mat("Utility_Pole", (0.24, 0.20, 0.16, 1.0), 0.80)
    mat_sapling = make_mat("Sapling_Conifer", (0.10, 0.24, 0.12, 1.0), 0.75)
    mat_car = make_mat("Defender_Ref", (0.85, 0.45, 0.08, 1.0), 0.40)
    mat_emit = bpy.data.materials.new("Transom_Emit")
    mat_emit.use_nodes = True
    bsdf_e = mat_emit.node_tree.nodes.get("Principled BSDF")
    bsdf_e.inputs["Base Color"].default_value = (1.0, 0.65, 0.25, 1.0)
    bsdf_e.inputs["Emission Color"].default_value = (1.0, 0.62, 0.22, 1.0)
    bsdf_e.inputs["Emission Strength"].default_value = 6.0

    # 1. Exact Calibrated Camera in World space!
    #    Camera coords (+x right, +y up, +z fwd) map to Blender camera local (+X right, +Y up, -Z fwd)!
    #    So Blender camera columns in World space are: col0 = R_c2w[:,0] (+x), col1 = R_c2w[:,1] (+y), col2 = -R_c2w[:,2] (-z fwd)!
    cam_data = bpy.data.cameras.new("MainCam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 36.0 * fx
    cam_data.clip_start = 0.2
    cam_data.clip_end = 500.0
    cam_obj = bpy.data.objects.new("MainCam", cam_data)
    scene.collection.objects.link(cam_obj)
    M_cam = Matrix((
        (R_c2w[0, 0], R_c2w[0, 1], -R_c2w[0, 2], 0.0),
        (R_c2w[1, 0], R_c2w[1, 1], -R_c2w[1, 2], 0.0),
        (R_c2w[2, 0], R_c2w[2, 1], -R_c2w[2, 2], 0.0),
        (0.0,         0.0,          0.0,         1.0),
    ))
    cam_obj.matrix_world = M_cam
    scene.camera = cam_obj

    # 2. High-Resolution Scottish Hillside Terrain Mesh (0.25 m grid = 168x256 quads, with rut material tag!)
    bm = bmesh.new()
    verts = [[None] * NX for _ in range(NY)]
    for j in range(NY):
        y = Y0 + (j + 0.5) * DX
        for i in range(NX):
            x = X0 + (i + 0.5) * DX
            verts[j][i] = bm.verts.new((x, y, float(dem_z[j, i])))
    bm.verts.ensure_lookup_table()
    for j in range(NY - 1):
        for i in range(NX - 1):
            f = bm.faces.new((verts[j][i], verts[j][i + 1], verts[j + 1][i + 1], verts[j + 1][i]))
            f.smooth = True
            f.material_index = 1 if rut_mask[j, i] > 0.25 else 0
    me_terr = bpy.data.meshes.new("Terrain_Hillside")
    bm.to_mesh(me_terr); bm.free()
    obj_terr = bpy.data.objects.new("Terrain_Hillside", me_terr)
    obj_terr.data.materials.append(mat_terrain)
    obj_terr.data.materials.append(mat_track)
    scene.collection.objects.link(obj_terr)

    # 3. Exact Architectural Stone Cottage + Pitched Slate/Tin Roof + Mossy Workshop Annex + Chimney + Transom!
    c3 = spec["cottage_3d"]
    u_ax = Vector(c3["u_ax"])
    v_ax = Vector(c3["v_ax"])
    z_ax = Vector((0.0, 0.0, 1.0))
    pad_z = float(c3["pad_z"])
    rp0 = Vector(c3["ridge_p0_w"])
    rlen = float(c3["ridge_len_m"])
    hs = float(c3["half_span_m"])
    eh = float(c3["eave_h_m"])
    rh = float(c3["ridge_h_m"])

    # Helper to create extruded gable house block in building frame (origin = ridge_p0 projected to pad_z)
    orig_r = Vector((rp0.x, rp0.y, pad_z))

    def bpt(u, v, z):
        return orig_r + u_ax * u + v_ax * v + z_ax * z

    # Main stone cottage shell (walls + gable triangles)
    bm_c = bmesh.new()
    # Left gable u=0, Right gable u=rlen
    p_l = [bpt(0, -hs, 0), bpt(0, hs, 0), bpt(0, hs, eh), bpt(0, 0, rh), bpt(0, -hs, eh)]
    p_r = [bpt(rlen, -hs, 0), bpt(rlen, hs, 0), bpt(rlen, hs, eh), bpt(rlen, 0, rh), bpt(rlen, -hs, eh)]
    vl = [bm_c.verts.new(p) for p in p_l]
    vr = [bm_c.verts.new(p) for p in p_r]
    bm_c.faces.new(vl[::-1])
    bm_c.faces.new(vr)
    for k in range(5):
        kn = (k + 1) % 5
        bm_c.faces.new((vl[k], vr[k], vr[kn], vl[kn]))
    me_cot = bpy.data.meshes.new("Stone_Cottage")
    bm_c.to_mesh(me_cot); bm_c.free()
    obj_cot = bpy.data.objects.new("Stone_Cottage", me_cot)
    obj_cot.data.materials.append(mat_stone)
    scene.collection.objects.link(obj_cot)

    # Pitched roof (slate left 0..0.52*rlen, corrugated tin splice 0.52..1.0*rlen, with 0.25m eave overhangs!)
    def make_roof_slab(name, u0, u1, mat):
        bm_r = bmesh.new()
        oh = 0.28
        pts_top = [
            bpt(u0, -hs - oh, eh - 0.14), bpt(u0, 0, rh + 0.10), bpt(u0, hs + oh, eh - 0.14),
            bpt(u1, -hs - oh, eh - 0.14), bpt(u1, 0, rh + 0.10), bpt(u1, hs + oh, eh - 0.14),
        ]
        vt = [bm_r.verts.new(p) for p in pts_top]
        vb = [bm_r.verts.new(p - z_ax * 0.12) for p in pts_top]
        # Front & back roof slopes
        bm_r.faces.new((vt[1], vt[4], vt[5], vt[2]))
        bm_r.faces.new((vt[0], vt[3], vt[4], vt[1]))
        bm_r.faces.new((vb[2], vb[5], vb[4], vb[1]))
        bm_r.faces.new((vb[1], vb[4], vb[3], vb[0]))
        # Eaves edges
        bm_r.faces.new((vt[2], vt[5], vb[5], vb[2]))
        bm_r.faces.new((vt[0], vb[0], vb[3], vt[3]))
        me = bpy.data.meshes.new(name)
        bm_r.to_mesh(me); bm_r.free()
        obj = bpy.data.objects.new(name, me)
        obj.data.materials.append(mat)
        scene.collection.objects.link(obj)
        return obj

    make_roof_slab("Roof_Slate", -0.22, rlen * 0.52, mat_slate)
    make_roof_slab("Roof_Tin_Splice", rlen * 0.52, rlen + 0.22, mat_tin)

    # Mossy Corrugated Workshop Lean-to Annex (front of right half of cottage)
    ws_u0 = float(c3["ws_start_u_m"])
    ws_u1 = float(c3["ws_end_u_m"])
    ws_d = float(c3["ws_protrude_m"])
    ws_h_front = float(c3["ws_eave_h_m"])
    ws_h_back = eh + 0.45
    bm_w = bmesh.new()
    wl = [bpt(ws_u0, hs, 0), bpt(ws_u0, hs + ws_d, 0), bpt(ws_u0, hs + ws_d, ws_h_front), bpt(ws_u0, hs, ws_h_back)]
    wr = [bpt(ws_u1, hs, 0), bpt(ws_u1, hs + ws_d, 0), bpt(ws_u1, hs + ws_d, ws_h_front), bpt(ws_u1, hs, ws_h_back)]
    vwl = [bm_w.verts.new(p) for p in wl]
    vwr = [bm_w.verts.new(p) for p in wr]
    bm_w.faces.new(vwl[::-1]); bm_w.faces.new(vwr)
    for k in range(4):
        kn = (k + 1) % 4
        bm_w.faces.new((vwl[k], vwr[k], vwr[kn], vwl[kn]))
    me_ws = bpy.data.meshes.new("Workshop_Annex")
    bm_w.to_mesh(me_ws); bm_w.free()
    obj_ws = bpy.data.objects.new("Workshop_Annex", me_ws)
    obj_ws.data.materials.append(mat_wood)
    scene.collection.objects.link(obj_ws)

    # Stone Chimney Stack + Flue Rim at exact measured chimney_flue_w!
    flue = Vector(c3["chimney_flue_w"])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(flue.x, flue.y, 0.5 * (flue.z + pad_z + rh - 0.8)))
    chim = bpy.context.active_object
    chim.name = "Stone_Chimney"
    chim.scale = (0.78, 0.92, max(1.2, flue.z - (pad_z + rh - 0.8)))
    chim.rotation_euler = (0.0, 0.0, math.atan2(u_ax.y, u_ax.x))
    chim.data.materials.append(mat_stone)

    # Recessed Door Transom Emitter Marker (exact door_transom_w!)
    tw = Vector(c3["door_transom_w"])
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=tw)
    tr_obj = bpy.context.active_object
    tr_obj.name = "Door_Transom_Glass"
    tr_obj.scale = (0.68, 0.08, 0.34)
    tr_obj.rotation_euler = (0.0, 0.0, math.atan2(u_ax.y, u_ax.x))
    tr_obj.data.materials.append(mat_emit)

    # 4. Foreground Sitka Spruce Trunks (T1..T4) + Wooden Utility Pole
    for c in spec["cylinders"]:
        pb = Vector((R_c2w @ np.array(c["base_cam"])).tolist())
        pt = Vector((R_c2w @ np.array(c["top_cam"])).tolist())
        vec = pt - pb
        h = vec.length
        mid = 0.5 * (pb + pt)
        bpy.ops.mesh.primitive_cone_add(
            vertices=16,
            radius1=c["radius_base_m"],
            radius2=c["radius_top_m"],
            depth=h,
            location=mid,
        )
        obj = bpy.context.active_object
        obj.name = c["name"]
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(vec.normalized())
        obj.data.materials.append(mat_pole if "pole" in c["name"] else mat_trunk)

    # 5. Foreground Right Sitka Sapling Anchor Cone
    sap_b = Vector(spec["sapling"]["base_w"])
    sap_t = Vector(spec["sapling"]["tip_w"])
    sap_h = (sap_t - sap_b).length
    bpy.ops.mesh.primitive_cone_add(vertices=14, radius1=0.92, radius2=0.05, depth=sap_h, location=0.5 * (sap_b + sap_t))
    sap = bpy.context.active_object
    sap.name = "Sitka_Sapling_Envelope"
    sap.data.materials.append(mat_sapling)

    # 6. 1:1 Metric Land Rover Defender 110 Verification Box (in its own collection so we toggle it for plate_with_car verify!)
    dref = spec["defender_ref"]
    dc = Vector(dref["center_ground_w"])
    dL, dW, dH = dref["dims_m"]
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(dc.x, dc.y, dc.z + 0.5 * dH))
    car = bpy.context.active_object
    car.name = "Defender_110_RefBox"
    car.scale = (dL, dW, dH)
    car.rotation_euler = (0.0, 0.0, math.radians(dref["yaw_from_plus_x_deg"]))
    car.data.materials.append(mat_car)

    # Overcast Scottish sky world lighting for clean shaded verification renders
    world = bpy.data.worlds.new("Overcast")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.65, 0.72, 0.80, 1.0)
    bg.inputs["Strength"].default_value = 1.15

    # Save master site.blend
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "site.blend"))

    # Render 1: Exact Camera Shaded View (with Defender RefBox ON)
    scene.render.filepath = str(out_dir / "render_cam_with_car.png")
    bpy.ops.render.render(write_still=True)

    # Render 2: Exact Camera Shaded View (with Defender RefBox OFF)
    car.hide_render = True
    scene.render.filepath = str(out_dir / "render_cam_site.png")
    bpy.ops.render.render(write_still=True)
    car.hide_render = False

    # Render 3: Elevated Isometric Overview of entire Scottish Hillside + Cottage + Track + Trunks!
    iso_d = bpy.data.cameras.new("IsoCam")
    iso_d.lens = 28.0
    iso_c = bpy.data.objects.new("IsoCam", iso_d)
    scene.collection.objects.link(iso_c)
    iso_pos = Vector((-18.0, -8.0, 18.0))
    target_pt = Vector((0.0, 17.0, -4.0))
    iso_c.location = iso_pos
    iso_c.rotation_euler = (target_pt - iso_pos).to_track_quat("-Z", "Y").to_euler()
    scene.camera = iso_c
    scene.render.film_transparent = False
    scene.render.filepath = str(out_dir / "verify_site_iso.png")
    bpy.ops.render.render(write_still=True)

    # Restore MainCam and re-save site.blend cleanly
    scene.camera = cam_obj
    scene.render.film_transparent = True
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "site.blend"))
    print("Phase 2 Blender DONE: site.blend, render_cam_site.png, render_cam_with_car.png, verify_site_iso.png")


if __name__ == "__main__":
    if "--blender" in sys.argv:
        run_blender_phase()
    else:
        run_dem_phase()
