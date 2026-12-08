"""AnyMachine Pass-Through Dual-Tambour Straddle Belly-Vault AGV + MuJoCo 4.0.1 (`alley_courier`).

Novel tamper-proof autonomous cargo delivery vehicle engineered for crystal-clear visible
vertical cargo dropping from the fixed security camera, with 100% real mechanical load paths,
automated zero-clash verification every frame, and unified 500 Hz MuJoCo 4.0.1 physics:

  1. 100% 6-Sided Sealed Armored Vault in Transit:
       - Monolithic chamfered matte-charcoal anodized inverted-U armored shell with sculpted
         smooth-shaded curved wheel-arch fenders and central cantilevered roof LiDAR bridge.
       - Synchronized Front & Rear 7-slat interlocking armored tambour vault doors sealed flush.
       - Left & Right 5-slat curved side-wall tambour belly curtains sealing the underside (`z=0.095m`).
       - Cargo (`2x stacked 4U matte-black rugged server cases`) rides completely enclosed at
         `z = +0.22 m` — zero street exposure, zero tampering.

  2. Crystal-Clear Backlit Pass-Through Drop & Unveiling (ZERO ramps, ZERO tipping, ZERO teleport!):
       - Inside the glowing backlit garage doorway, BOTH front & rear armored tambour doors glide
         UP precision brushed-titanium curved C-tracks and tuck flat into front/rear roof pockets
         cleanly underneath the raised central LiDAR sensor bridge (zero clash!).
       - Simultaneously, left & right armored belly curtains glide outward and curve 90 deg UP
         inside hollow side-sponson pockets — opening a 100% FULL PASS-THROUGH INVERTED-U ARCH!
       - Warm garage interior backlight floods straight through the open arch + beneath the
         suspended 4U cases (`22 cm` bright floor gap!) while the internal vault ceiling LED turns ON.
       - Recessed double-rail vertical elevators lower the 4U cases smoothly `22 cm -> 0.0 cm` straight
         onto concrete right in view of the camera; PTFE-lined forged-titanium L-blades retract
         `7.5 cm` outward into the `13 cm` wheel-free mid-sponsons so MuJoCo gravity settles the
         28 kg stack flat (`0.00 mm`, `0.0 deg`), then tuck up cleanly inside the sponsons.
       - The open arched AGV reverses dead-straight `1.02 m` backward off the planted 4U cases,
         fires a crisp 3-frame FRONT-ONLY 6000K optical verification flash onto the cases & bay
         interior (strictly forward hemisphere, zero rear bleed!), glides both tambour doors &
         belly curtains flush shut, curves compactly to point `o` (>1.0m clear of door-opener),
         and exits dead-straight left behind the brick wall BEFORE the shutter starts closing.

  3. Strict Zero-Vanish Timeline Sync:
       - `DURATION = 23.45 s > shutter_sealed (21.59 s) + 1.8 s` and `> alley_garage end (22.94 s)`.

Run on GPU worker (Blender 5.2 + MuJoCo 4.0.1):
  CUDA_VISIBLE_DEVICES=0 ./blender/run --python-exit-code 1 -b -P harness/stages/event_alley_agv.py -- scenes/02a-night-laundry alley_courier
"""
import json
import math
import struct
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from harness.lib.agv_vault_mujoco import VaultAgvSpec, quintic, simulate_vault_agv_mujoco
from harness.lib.diag_wheeled_prop import render_wheeled_prop_diagnostic

argv = sys.argv[sys.argv.index("--") + 1:]
sd = Path(argv[0]).resolve()
actor_id = argv[1] if len(argv) > 1 else "alley_courier"
bundle_dir = sd / "bundle"
proxy_dir = sd / "proxy"
act_dir = sd / "actors" / actor_id
act_dir.mkdir(parents=True, exist_ok=True)
ready_blend = act_dir / "mpfb" / "courier_ready.blend"
bjson_path = bundle_dir / "bundle.json"
bjson = json.loads(bjson_path.read_text())

FPS = 20.0
SUB = 2
FPS_SIM = FPS * SUB
SPEC = VaultAgvSpec()


def oct_encode(nrm: np.ndarray):
    n = nrm / np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6)
    l1 = np.abs(n[:, 0]) + np.abs(n[:, 1]) + np.abs(n[:, 2])
    ox = n[:, 0] / np.maximum(l1, 1e-6)
    oy = n[:, 1] / np.maximum(l1, 1e-6)
    neg = n[:, 2] < 0.0
    sx = np.where(ox >= 0.0, 1.0, -1.0)
    sy = np.where(oy >= 0.0, 1.0, -1.0)
    ox2 = np.where(neg, (1.0 - np.abs(oy)) * sx, ox)
    oy2 = np.where(neg, (1.0 - np.abs(ox)) * sy, oy)
    ux = np.clip(np.round(ox2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    uy = np.clip(np.round(oy2 * 127.0), -127, 127).astype(np.int8).view(np.uint8)
    return ux, uy


def compute_vertex_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    ln = np.linalg.norm(vn, axis=-1, keepdims=True)
    return (vn / np.maximum(ln, 1e-8)).astype(np.float32)


# ------------------------------------------------------------------ 1. Exact 3-VP Bay Coordinate Basis (100% locked to event_alley_garage.py!)
def calibrate_bay_frame():
    fx = float(bjson["air"]["fx"])
    fy = float(bjson["air"]["fy"])
    TL = np.array([0.8950, 0.2485], dtype=np.float64)
    TR = np.array([0.9800, 0.2495], dtype=np.float64)
    BL = np.array([0.8930, 0.3835], dtype=np.float64)
    BR = np.array([0.9765, 0.3865], dtype=np.float64)

    def ray_uv(u, v):
        return np.array([(u - 0.5) / fx, -(v - 0.5) / fy, 1.0], dtype=np.float64)

    d_in = ray_uv(1.028, 0.208)
    d_in /= np.linalg.norm(d_in)
    z_bay = -d_in

    Z_BL = 29.50
    Z_BR = Z_BL * ((BL[1] - TL[1]) / (BR[1] - TR[1]))
    pBL = ray_uv(*BL) * Z_BL
    pBR = ray_uv(*BR) * Z_BR
    pTL = ray_uv(*TL) * (Z_BL - 0.41)
    pTR = ray_uv(*TR) * (Z_BR - 0.41)
    x_raw = 0.5 * ((pBR - pBL) + (pTR - pTL))
    y_raw = 0.5 * ((pTL - pBL) + (pTR - pBR))
    W_bay = float(np.linalg.norm(x_raw))
    H_bay = float(np.linalg.norm(y_raw))
    x_bay = x_raw / W_bay
    y_bay = y_raw / H_bay
    s_phys = 2.44 / H_bay
    pBL *= s_phys; pBR *= s_phys; W_bay *= s_phys; H_bay *= s_phys
    origin = 0.5 * (pBL + pBR)
    B = np.stack([x_bay, y_bay, z_bay], axis=1)
    return origin, B, W_bay, H_bay


ORIGIN_BAY, B_BAY, W_BAY, H_BAY = calibrate_bay_frame()
print(f"[vault-agv] locked to 3-VP bay: origin={ORIGIN_BAY.round(3)} W={W_BAY:.3f} H={H_BAY:.3f}", flush=True)


# ------------------------------------------------------------------ 2. Non-Holonomic Straddle Trajectory & Zero-Vanish Timeline Sync
GARAGE_OFFSET_S = 3.84
GARAGE_DUR_S = float(bjson.get("events", {}).get("alley_garage", {}).get("duration_s", 19.10))
SHUTTER_SEALED_S = GARAGE_OFFSET_S + 17.75   # 21.59 s exact shutter-fully-closed timestamp!

# Approach spline: emerges from behind far-left brick wall -> curves smoothly into x = -0.50 ->
# drives straight inside left-center garage bay (`z = -0.74`, >0.5m clear of door-opener!).
WAYPOINTS_XZ = np.array([
    [-4.35,  4.05],
    [-3.05,  4.05],
    [-1.85,  3.95],
    [-1.08,  3.35],
    [-0.68,  2.20],
    [-0.52,  1.05],
    [-0.50,  0.10],
    [-0.50, -0.74],  # cargo (dead-centered y=0) lands at (-0.50, 0.00, -0.74) cleanly inside bay!
], dtype=np.float64)


def catmull_rom(pts: np.ndarray, u: float) -> np.ndarray:
    n = len(pts) - 1
    s = max(0.0, min(float(n) - 1e-6, u * n))
    i = int(s)
    t = s - i
    p0, p1 = pts[max(0, i - 1)], pts[i]
    p2, p3 = pts[min(n, i + 1)], pts[min(n, i + 2)]
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


arc_u = np.linspace(0.0, 1.0, 900)
arc_xz = np.array([catmull_rom(WAYPOINTS_XZ, float(u)) for u in arc_u], dtype=np.float64)
arc_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arc_xz, axis=0), axis=1))])
APP_LEN = float(arc_s[-1])

# Crisp, readable timeline synced to untouched alley_garage (opens 4.64..6.39s, closes 19.49..21.59s, ends 22.94s!)
T_APPROACH = 7.75    # 0.00..7.75s: sealed vault glides smoothly into backlit doorway (1.36s after shutter opens)
T_DROP     = 3.30    # 7.75..11.05s: BOTH tambour doors + belly curtains open (bright pass-through arch!) ->
                     #               1.45s smooth visible 22cm vertical drop -> blades retract & tuck!
T_UNVEIL   = 1.85    # 11.05..12.90s: dead-straight 1.05m straddle pull-back off the planted 4U cases!
T_SEAL     = 1.05    # 12.90..13.95s: FRONT-ONLY 6000K optical verification flash + dual tambour & belly reseal!
T_ARC_O    = 1.70    # 13.95..15.65s: compact 0.88m non-holonomic curve to point `o` (>1.0m clear of door-opener!)
T_HOLD_O   = 0.25    # 15.65..15.90s: crisp pause at `o` aligned dead-straight left (-80 deg)
T_EXIT     = 2.95    # 15.90..18.85s: dead-straight exit left behind brick corner (0.64s BEFORE shutter closes!)
T_TAIL     = max(4.60, (GARAGE_OFFSET_S + GARAGE_DUR_S + 0.51) - (T_APPROACH + T_DROP + T_UNVEIL + T_SEAL + T_ARC_O + T_HOLD_O + T_EXIT))
DURATION   = T_APPROACH + T_DROP + T_UNVEIL + T_SEAL + T_ARC_O + T_HOLD_O + T_EXIT + T_TAIL
assert DURATION >= SHUTTER_SEALED_S + 1.5, f"Cargo vanish risk: DURATION={DURATION:.2f} < sealed+1.5!"
assert DURATION >= GARAGE_OFFSET_S + GARAGE_DUR_S + 0.3, "Must outlive alley_garage!"

N_FRAMES = int(round(DURATION * FPS)) + 1
N_SIM    = (N_FRAMES - 1) * SUB + 1
print(f"[vault-timeline] app={T_APPROACH:.2f} drop={T_DROP:.2f} unveil={T_UNVEIL:.2f} seal={T_SEAL:.2f} arc={T_ARC_O:.2f} exit={T_EXIT:.2f} tail={T_TAIL:.2f} -> {DURATION:.2f}s ({N_FRAMES}f @ {FPS:.0f}fps, shutter seals @ {SHUTTER_SEALED_S:.2f}s)", flush=True)


def _smooth_trap(u: float, r_in: float = 0.20, r_out: float = 0.22) -> float:
    if u <= 0.0 or u >= 1.0:
        return 0.0
    return (quintic(u / r_in) if u < r_in else 1.0) * (quintic((1.0 - u) / r_out) if u > (1.0 - r_out) else 1.0)


_ug = np.linspace(0.0, 1.0, 400)
_area_app = float(np.trapezoid([_smooth_trap(u, 0.14, 0.22) for u in _ug], _ug))
_area_unv = float(np.trapezoid([_smooth_trap(u, 0.22, 0.22) for u in _ug], _ug))
_area_arc = float(np.trapezoid([_smooth_trap(u, 0.22, 0.24) for u in _ug], _ug))
_area_ext = float(np.trapezoid([_smooth_trap(u, 0.18, 0.16) for u in _ug], _ug))


def _spline_at_s(sv: float):
    sc = float(np.clip(sv, 0.0, APP_LEN))
    x = float(np.interp(sc, arc_s, arc_xz[:, 0]))
    z = float(np.interp(sc, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, sc - 0.18), min(APP_LEN, sc + 0.18)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    return x, z, math.atan2(tx, tz)


agv_xz     = np.zeros((N_SIM, 2), dtype=np.float64)
agv_yaw    = np.zeros(N_SIM, dtype=np.float64)
door_open  = np.zeros(N_SIM, dtype=np.float64)  # 0 = flush sealed front+rear tambour, 1 = flat in roof pockets!
belly_open = np.zeros(N_SIM, dtype=np.float64)  # 0 = flat sealed underside, 1 = curved 90deg UP inside sponsons!
elev_h     = np.full(N_SIM, SPEC.transit_lift_z, dtype=np.float64)  # MuJoCo rail bottom-of-cargo height (0.22 -> 0.011m)
elev_vis_z = np.full(N_SIM, SPEC.transit_lift_z, dtype=np.float64)  # Visual carriage Z (tucks back UP to 0.22m after drop!)
clamp_open = np.zeros(N_SIM, dtype=np.float64)  # 0 = engaged under cargo, 1 = retracted 7.5cm into mid-sponson!
flash_pwr  = np.zeros(N_SIM, dtype=np.float64)
led_pulse  = np.zeros(N_SIM, dtype=np.float64)

T1 = T_APPROACH
T2 = T1 + T_DROP
T3 = T2 + T_UNVEIL
T4 = T3 + T_SEAL
T5 = T4 + T_ARC_O
T6 = T5 + T_HOLD_O
T7 = T6 + T_EXIT
YAW_EXIT = math.pi + math.radians(100.0)  # 280 deg == -80 deg (crisp straight left exit!)

s_app_cur = 0.0
x0, z0, y0 = _spline_at_s(0.0)
agv_xz[0] = [x0, z0]
agv_yaw[0] = y0

for k in range(N_SIM):
    t = k / FPS_SIM
    dt = 1.0 / FPS_SIM
    if k > 0:
        if t <= T1:
            u = t / T1
            v_app = APP_LEN * (_smooth_trap(u, 0.14, 0.22) / _area_app) / T1
            s_app_cur = min(APP_LEN, s_app_cur + v_app * dt)
            xk, zk, yk = _spline_at_s(s_app_cur)
            dy = math.atan2(math.sin(yk - agv_yaw[k - 1]), math.cos(yk - agv_yaw[k - 1]))
            agv_yaw[k] = agv_yaw[k - 1] + dy
            agv_xz[k] = [xk, zk]
        elif t <= T2:
            agv_xz[k] = agv_xz[k - 1]
            agv_yaw[k] = agv_yaw[k - 1]
        elif t <= T3:
            # Dead-straight 1.05 m straddle unveiling pull-back (+z, yaw locked to pi!)
            u = (t - T2) / T_UNVEIL
            env = _smooth_trap(u, 0.22, 0.22) / _area_unv
            v_unv = -1.05 * env / T_UNVEIL
            agv_yaw[k] = agv_yaw[k - 1]
            ym = agv_yaw[k]
            agv_xz[k] = agv_xz[k - 1] + np.array([math.sin(ym), math.cos(ym)]) * (v_unv * dt)
        elif t <= T4:
            agv_xz[k] = agv_xz[k - 1]
            agv_yaw[k] = agv_yaw[k - 1]
        elif t <= T5:
            # Compact 0.88 m non-holonomic reverse-right curve to point `o` (>1.0m clear of door-opener!)
            u = (t - T4) / T_ARC_O
            env = _smooth_trap(u, 0.22, 0.24) / _area_arc
            v_arc = -0.88 * env / T_ARC_O
            w_yaw = (YAW_EXIT - math.pi) * env / T_ARC_O
            agv_yaw[k] = agv_yaw[k - 1] + w_yaw * dt
            ym = 0.5 * (agv_yaw[k] + agv_yaw[k - 1])
            agv_xz[k] = agv_xz[k - 1] + np.array([math.sin(ym), math.cos(ym)]) * (v_arc * dt)
        elif t <= T6:
            agv_xz[k] = agv_xz[k - 1]
            agv_yaw[k] = agv_yaw[k - 1]
        elif t <= T7:
            # Dead-straight brisk glide LEFT behind the brick corner!
            u = (t - T6) / T_EXIT
            env = _smooth_trap(u, 0.18, 0.16) / _area_ext
            v_ext = 4.20 * env / T_EXIT
            agv_yaw[k] = agv_yaw[k - 1]
            ym = agv_yaw[k]
            agv_xz[k] = agv_xz[k - 1] + np.array([math.sin(ym), math.cos(ym)]) * (v_ext * dt)
        else:
            agv_xz[k] = agv_xz[k - 1]
            agv_yaw[k] = agv_yaw[k - 1]

    # Exact mechanical choreography:
    #   [T1+0.05 .. T1+0.90]: BOTH front & rear 7-slat tambour doors glide UP + left/right belly curtains tuck UP!
    #                         -> Bright warm garage backlight floods straight through the open pass-through arch,
    #                            showing the 4U cases suspended 22 cm above the concrete floor!
    #   [T1+1.00 .. T1+2.40]: Smooth 1.40s visible hydraulic vertical lowering (`22 cm -> 1.1 cm`) inside backlit arch!
    #   [T1+2.40 .. T1+2.85]: Forged-titanium L-blades retract 7.5 cm outward into mid-sponsons -> MuJoCo settles 1.1cm!
    #   [T1+2.85 .. T1+3.25]: Retracted elevator carriage tucks cleanly UP to z = 0.22 m inside mid-sponsons!
    #   [T2 .. T3]:           Open pass-through arch reverses dead-straight 1.05 m off the stationary 4U cases!
    #   [T3+0.12]:            Crisp 3-frame FRONT-ONLY 6000K optical verification flash onto the unveiled 4U cases!
    #   [T3+0.20 .. T4-0.05]: Front & rear tambour doors + belly curtains glide flush shut!
    u_open  = quintic((t - (T1 + 0.05)) / 0.85)
    u_close = quintic((t - (T3 + 0.20)) / 0.80)
    door_open[k]  = u_open * (1.0 - u_close)
    belly_open[k] = quintic((t - (T1 + 0.05)) / 0.80) * (1.0 - quintic((t - (T3 + 0.24)) / 0.76))

    u_lower = quintic((t - (T1 + 1.00)) / 1.40)
    u_clamp = quintic((t - (T1 + 2.40)) / 0.45)
    u_tuck  = quintic((t - (T1 + 2.85)) / 0.38)
    z_low = SPEC.blade_thick_m + 0.001  # 0.011 m (1mm clear above concrete!)
    elev_h[k]     = SPEC.transit_lift_z * (1.0 - u_lower) + z_low * u_lower
    elev_vis_z[k] = elev_h[k] * (1.0 - u_tuck) + 0.220 * u_tuck
    clamp_open[k] = u_clamp

    # Crisp 3-frame FRONT-ONLY 6000K optical verification flash right after unveiling pull-back!
    dt_fl = abs(t - (T3 + 0.12))
    if dt_fl <= 0.045:   flash_pwr[k] = 1.00
    elif dt_fl <= 0.095: flash_pwr[k] = 0.52
    elif dt_fl <= 0.145: flash_pwr[k] = 0.14
    else:                flash_pwr[k] = 0.0

    # Subtle status LED pulse during active unseal/drop/unveil
    led_pulse[k] = 0.42 + 0.35 * (0.5 + 0.5 * math.sin(t * 5.2)) if (T1 < t < T4) else 0.32

d_op = np.hypot(agv_xz[:, 0] - 0.52, agv_xz[:, 1] - (-0.35))
k_unv = int(round(T3 * FPS_SIM))
k_o = int(round(T5 * FPS_SIM))
print(f"[vault-path] stop=({agv_xz[int(T1*FPS_SIM),0]:+.2f},{agv_xz[int(T1*FPS_SIM),1]:+.2f}) -> "
      f"unveiled=({agv_xz[k_unv,0]:+.2f},{agv_xz[k_unv,1]:+.2f}) -> "
      f"point_o=({agv_xz[k_o,0]:+.2f},{agv_xz[k_o,1]:+.2f}) yaw_o={math.degrees(agv_yaw[k_o]):.1f}deg -> "
      f"exit=({agv_xz[-1,0]:+.2f},{agv_xz[-1,1]:+.2f}), min_dist_opener={float(d_op.min()):.2f}m", flush=True)


# ------------------------------------------------------------------ 3. Real 500 Hz MuJoCo 4.0.1 Rigid-Body Simulation!
mj = simulate_vault_agv_mujoco(
    agv_xz_bay=agv_xz,
    agv_yaw_bay=agv_yaw,
    elev_height_m=elev_h,
    clamp_open=clamp_open,
    fps=FPS_SIM,
    spec=SPEC,
)
mj_tel = mj["telemetry"]
print(f"[vault-mujoco] 500Hz multi-body telemetry: {mj_tel}", flush=True)
assert mj_tel["max_lateral_wheel_slip_mm_per_frame"] <= 0.5, "Non-holonomic wheel slip exceeded!"
assert abs(mj_tel["cargo_final_pitch_deg"]) <= 1.5, f"Cargo tipped! pitch={mj_tel['cargo_final_pitch_deg']}"
assert abs(mj_tel["cargo_final_bottom_mm"]) <= 3.0, f"Cargo floating! bot={mj_tel['cargo_final_bottom_mm']}"

# Render Top-Down Tire-Trail & Continuous 22cm -> 0cm Cargo-Height Diagnostic PNG!
diag_png = proxy_dir / "agv_mujoco_diag.png"
render_wheeled_prop_diagnostic(
    out_png=diag_png,
    fps=FPS_SIM,
    root_xz=agv_xz,
    dolly_xz=agv_xz,
    dolly_yaw=agv_yaw,
    dolly_tilt=door_open * math.radians(25.0),
    wheel_L_xz=mj["wheel_L_xz"],
    wheel_R_xz=mj["wheel_R_xz"],
    lat_slip_mm=mj["lat_slip_mm"],
    hand_deflect_cm=mj["cargo_bottom_y"] * 100.0,  # continuous cargo bottom height (22.0 cm -> 0.0 cm)!
    title="02a-night-laundry Pass-Through Straddle Belly-Vault AGV — MuJoCo 4.0.1 (22cm visible vertical drop)",
    t_markers={
        "OPEN ARCH": T1 + 0.05,
        "DROP 22->0": T1 + 1.00,
        "UNVEIL": T2,
        "FRONT FLASH": T3 + 0.12,
        "POINT o": T5,
        "SEALED": SHUTTER_SEALED_S,
    },
    bay_w=W_BAY,
    cargo_xz=(float(mj["cargo_pos_bay"][-1, 0]), float(mj["cargo_pos_bay"][-1, 2])),
    opener_xz=(0.52, -0.35),
)
print(f"[vault-mujoco] wrote tire-trail & cargo diagnostic -> {diag_png}", flush=True)


# ------------------------------------------------------------------ 4. Build Pass-Through Dual-Tambour Straddle Belly-Vault AGV in Blender 5.2!
# Local convention (matches bay_point_to_mat): +X = LEFT, -Y = FRONT, +Z = UP!
bpy.ops.wm.read_homefile(use_empty=True)

assert ready_blend.exists(), f"Missing {ready_blend}"
with bpy.data.libraries.load(str(ready_blend), link=False) as (df, dt):
    dt.objects = ["Courier_cases"]
for o in dt.objects:
    bpy.context.scene.collection.objects.link(o)
cases_obj = bpy.data.objects["Courier_cases"]
cases_obj.parent = None
cases_obj.location = (0, 0, 0)
cases_obj.rotation_euler = (0, 0, 0)

_c_co = np.array([v.co[:] for v in cases_obj.data.vertices], dtype=np.float64)
_c_min, _c_max = _c_co.min(axis=0), _c_co.max(axis=0)
_c_ctr = 0.5 * (_c_min + _c_max)
_c_ext = _c_max - _c_min
_sx = (2.0 * SPEC.case_half_w) / max(_c_ext[0], 1e-4)
_sy = (2.0 * SPEC.case_half_d) / max(_c_ext[1], 1e-4)
_sz = (2.0 * SPEC.case_half_h) / max(_c_ext[2], 1e-4)
for v in cases_obj.data.vertices:
    v.co.x = (v.co.x - _c_ctr[0]) * _sx
    v.co.y = (v.co.y - _c_ctr[1]) * _sy
    v.co.z = (v.co.z - _c_ctr[2]) * _sz
cases_obj.data.update()
print(f"[vault-cases] matched Courier_cases to MuJoCo box: ({2*SPEC.case_half_w:.3f}, {2*SPEC.case_half_d:.3f}, {2*SPEC.case_half_h:.3f})m", flush=True)


def _add_box(bm, center, size, bevel=0.0, segs=1, rot_eul=(0.0, 0.0, 0.0)):
    mat = Matrix.Translation(center) @ Euler(rot_eul, "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    if bevel > 1e-4:
        verts = ret["verts"]
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=segs, affect="EDGES", clamp_overlap=True)


def _add_cyl(bm, center, radius, depth, segs=24, axis="Z", rot_eul=None):
    if rot_eul is None:
        if axis == "X":
            rot_eul = (0.0, math.pi * 0.5, 0.0)
        elif axis == "Y":
            rot_eul = (math.pi * 0.5, 0.0, 0.0)
        else:
            rot_eul = (0.0, 0.0, 0.0)
    mat = Matrix.Translation(center) @ Euler(rot_eul, "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=depth, matrix=mat)


def _add_extruded_profile_x(bm, yz_pts: list[tuple[float, float]], x0: float, x1: float):
    v_a = [bm.verts.new((x0, y, z)) for (y, z) in yz_pts]
    v_b = [bm.verts.new((x1, y, z)) for (y, z) in yz_pts]
    n = len(yz_pts)
    bm.faces.new(v_a[::-1])
    bm.faces.new(v_b)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([v_a[i], v_a[j], v_b[j], v_b[i]])


def _add_extruded_profile_y(bm, xz_pts: list[tuple[float, float]], y0: float, y1: float):
    v_a = [bm.verts.new((x, y0, z)) for (x, z) in xz_pts]
    v_b = [bm.verts.new((x, y1, z)) for (x, z) in xz_pts]
    n = len(xz_pts)
    bm.faces.new(v_a)
    bm.faces.new(v_b[::-1])
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([v_a[i], v_b[i], v_b[j], v_a[j]])


def _add_wheel_arch_fender(bm, x_in: float, x_out: float, y_ctr: float, z_ctr: float, r_in: float, r_out: float, n_seg: int = 28):
    angs = np.linspace(math.radians(-10.0), math.radians(190.0), n_seg + 1)
    t_stations = [0.0, 0.65, 0.90, 1.0]
    r_offs     = [0.004, 0.002, -0.004, -0.010]
    rings_out, rings_in = [], []
    for ts, dr in zip(t_stations, r_offs):
        xs = x_in + (x_out - x_in) * ts
        ro = r_out + dr
        ri = r_in + (0.0 if ts < 0.9 else 0.002)
        rings_out.append([bm.verts.new((xs, y_ctr + ro * math.cos(a), z_ctr + ro * math.sin(a))) for a in angs])
        rings_in.append([bm.verts.new((xs, y_ctr + ri * math.cos(a), z_ctr + ri * math.sin(a))) for a in angs])
    for si in range(len(t_stations) - 1):
        for ai in range(n_seg):
            bm.faces.new([rings_out[si][ai], rings_out[si][ai + 1], rings_out[si + 1][ai + 1], rings_out[si + 1][ai]])
            bm.faces.new([rings_in[si][ai + 1], rings_in[si][ai], rings_in[si + 1][ai], rings_in[si + 1][ai + 1]])
    for ai in range(n_seg):
        bm.faces.new([rings_out[-1][ai], rings_out[-1][ai + 1], rings_in[-1][ai + 1], rings_in[-1][ai]])
        bm.faces.new([rings_in[0][ai], rings_in[0][ai + 1], rings_out[0][ai + 1], rings_out[0][ai]])
    for si in range(len(t_stations) - 1):
        bm.faces.new([rings_in[si][0], rings_out[si][0], rings_out[si + 1][0], rings_in[si + 1][0]])
        bm.faces.new([rings_out[si][-1], rings_in[si][-1], rings_in[si + 1][-1], rings_out[si + 1][-1]])


def _bm_to_obj(name: str, bm: bmesh.types.BMesh, uv_rect=(0.02, 0.02, 0.46, 0.96), smooth=False):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    uv_lay = bm.loops.layers.uv.verify()
    u0, v0, u1, v1 = uv_rect
    du, dv = u1 - u0, v1 - v0
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for lp in f.loops:
            co = lp.vert.co
            if az >= ax and az >= ay:
                uu, vv = (co.x * 0.75 + 0.5) % 1.0, (co.y * 0.75 + 0.5) % 1.0
            elif ax >= ay:
                uu, vv = (co.y * 0.75 + 0.5) % 1.0, (co.z * 0.75 + 0.5) % 1.0
            else:
                uu, vv = (co.x * 0.75 + 0.5) % 1.0, (co.z * 0.75 + 0.5) % 1.0
            lp[uv_lay].uv = (u0 + uu * du, v0 + vv * dv)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# --- Part A: Symmetric Pass-Through Monolithic Inverted-U Armored Shell + Cantilevered LiDAR Bridge (pid = 0) ---
# Overall symmetric length: y in [-0.62, +0.62 m] (1.24 m), clear pass-through arch |x|<=0.305, z<=0.640 m!
bm_shell = bmesh.new()
bm_fend  = bmesh.new()

for sgn in (+1.0, -1.0):
    # Symmetric Front & Rear cheek pillars flanking the central wheel-free mid-sponson elevator slot!
    # Mid-sponson vertical elevator slot spans y in [-0.155, +0.155] (31 cm wide, wheel-free between y=+/-0.36 axles!).
    # Inner curtain cavity runs inside |x| in [0.312, 0.334] while elevator rods sit at |x| = 0.354 -> 14mm separation!
    _add_box(bm_shell, (sgn * 0.362, -0.388, 0.370), (0.044, 0.460, 0.560), bevel=0.010, segs=2)  # front inner-backing pillar
    _add_box(bm_shell, (sgn * 0.362, +0.388, 0.370), (0.044, 0.460, 0.560), bevel=0.010, segs=2)  # rear inner-backing pillar
    # Thin front & rear arch trim cheeks at |x| = 0.305..0.318 (just around front/rear opening edges)
    _add_box(bm_shell, (sgn * 0.312, -0.585, 0.370), (0.014, 0.068, 0.560), bevel=0.004)
    _add_box(bm_shell, (sgn * 0.312, +0.585, 0.370), (0.014, 0.068, 0.560), bevel=0.004)

    # ONE CONTINUOUS SCULPTED OUTER SIDE FLANK curving cleanly over front (-0.36) and rear (+0.36) wheel arches!
    flank_pts = [(-0.620, 0.708), (-0.620, 0.360)]
    for ai in range(13):
        a = math.radians(150.0 - 140.0 * ai / 12.0)
        flank_pts.append((-0.360 + 0.196 * math.cos(a), SPEC.wheel_radius + 0.196 * math.sin(a)))
    flank_pts.extend([(-0.155, 0.082), (+0.155, 0.082)])
    for ai in range(13):
        a = math.radians(170.0 - 140.0 * ai / 12.0)
        flank_pts.append((+0.360 + 0.196 * math.cos(a), SPEC.wheel_radius + 0.196 * math.sin(a)))
    flank_pts.extend([(+0.620, 0.360), (+0.620, 0.708)])
    x_fl_in, x_fl_out = (0.384, 0.438) if sgn > 0 else (-0.438, -0.384)
    _add_extruded_profile_x(bm_shell, flank_pts, x_fl_in, x_fl_out)

    # Rounded upper inner-tunnel arch fillet along full pass-through arch (|x| in [0.258, 0.306], z in [0.592, 0.642])
    arc_pts = [(sgn * 0.306, 0.642), (sgn * 0.258, 0.642)]
    for ai in range(9):
        th = math.radians(90.0 * ai / 8.0)
        arc_pts.append((sgn * (0.258 + 0.048 * math.sin(th)), 0.594 + 0.048 * math.cos(th)))
    arc_pts.append((sgn * 0.306, 0.594))
    if sgn < 0:
        arc_pts = arc_pts[::-1]
    _add_extruded_profile_y(bm_shell, arc_pts, -0.585, +0.585)

    # Front & Rear sculpted proud curved wheel-arch fenders (smooth-shaded!)
    for y_ax in (-0.360, +0.360):
        _add_wheel_arch_fender(
            bm_fend,
            x_in=sgn * 0.382,
            x_out=sgn * 0.525,
            y_ctr=y_ax,
            z_ctr=SPEC.wheel_radius,
            r_in=0.192,
            r_out=0.216,
            n_seg=28,
        )

# Structural Pass-Through Roof Arch Slab (z in [0.640, 0.746 m] -> 10.6 cm structural roof bridge directly beneath tambour pocket!)
_add_box(bm_shell, (0.0, 0.0, 0.693), (0.614, 1.130, 0.106), bevel=0.014, segs=2)

# Left & Right Sleek Chamfered Roof Rails flanking the full-length flush tambour roof channel (y in [-0.620, +0.620])
for sgn in (+1.0, -1.0):
    rail_prof = [
        (sgn * 0.298, 0.640),
        (sgn * 0.438, 0.640),
        (sgn * 0.438, 0.708),
        (sgn * 0.362, 0.782),
        (sgn * 0.298, 0.782),
    ]
    if sgn < 0:
        rail_prof = rail_prof[::-1]
    _add_extruded_profile_y(bm_shell, rail_prof, -0.620, +0.620)

# Symmetric Front & Rear Upper Chamfered Eyebrow Fascias (forward/behind tambour entry curves!)
_add_box(bm_shell, (0.0, -0.616, 0.678), (0.870, 0.036, 0.064), bevel=0.014, segs=2)
_add_box(bm_shell, (0.0, +0.616, 0.678), (0.870, 0.036, 0.064), bevel=0.014, segs=2)

# Sleek Cantilevered Central Roof Sensor Bridge (spans y in [-0.11, +0.11], z in [0.782, 0.802 m] —
# 14 mm cleanly ABOVE the flat tambour door slats at z = 0.760 m so BOTH doors tuck safely underneath!)
bridge_prof = [
    (-0.110, 0.782),
    (+0.110, 0.782),
    (+0.088, 0.802),
    (-0.088, 0.802),
]
_add_extruded_profile_x(bm_shell, bridge_prof, -0.362, +0.362)

# Low-Profile Centered Roof LiDAR Puck mounted cleanly atop the Central Sensor Bridge (z = 0.802..0.844 m!)
_add_cyl(bm_fend, (0.0, 0.0, 0.808), 0.082, 0.014, segs=36, axis="Z")
_add_cyl(bm_fend, (0.0, 0.0, 0.826), 0.066, 0.028, segs=36, axis="Z")
_add_cyl(bm_fend, (0.0, 0.0, 0.842), 0.062, 0.008, segs=36, axis="Z")

agv_shell_obj = _bm_to_obj("AGV_shell", bm_shell, uv_rect=(0.02, 0.02, 0.24, 0.48), smooth=False)
agv_fend_obj  = _bm_to_obj("AGV_fenders", bm_fend, uv_rect=(0.02, 0.02, 0.24, 0.48), smooth=True)


# --- Part B: Precision Brushed-Titanium Tracks, Recessed Double Guide Rods & Front Optical Scanner (pid = 1) ---
bm_tracks = bmesh.new()

# Exact 1D track curve for BOTH Front (end_sgn = -1) & Rear (end_sgn = +1) 7-slat armored tambour doors!
# Vertical face: |y| = 0.580, z in [0.095, 0.682] (L_vert = 0.587 m)
# Quarter-circle curve: R = 0.078 m -> center (|y| = 0.502, z = 0.682), L_arc = 0.1225 m -> ends at (|y| = 0.502, z = 0.760)
# Horizontal roof pocket: |y| from 0.502 inward to 0.025 (L_flat = 0.477 m), z = 0.760 m!
TAMB_Y_END   = 0.580
TAMB_Z_BOT   = 0.095
TAMB_Z_ARC   = 0.682
TAMB_R_ARC   = 0.078
TAMB_Y_ARC   = TAMB_Y_END - TAMB_R_ARC     # 0.502
TAMB_Z_ROOF  = TAMB_Z_ARC + TAMB_R_ARC     # 0.760
TAMB_L_VERT  = TAMB_Z_ARC - TAMB_Z_BOT     # 0.587
TAMB_L_ARC   = 0.5 * math.pi * TAMB_R_ARC  # 0.1225


def tambour_track_pose(s: float, end_sgn: float) -> tuple[float, float, float]:
    """Return (y, z, pitch_x_rad) for Front (end_sgn=-1) or Rear (end_sgn=+1) tambour door slat."""
    if s <= TAMB_L_VERT:
        return end_sgn * TAMB_Y_END, TAMB_Z_BOT + s, 0.0
    elif s <= TAMB_L_VERT + TAMB_L_ARC:
        th = (s - TAMB_L_VERT) / TAMB_R_ARC
        y_abs = TAMB_Y_ARC + TAMB_R_ARC * math.cos(th)
        z = TAMB_Z_ARC + TAMB_R_ARC * math.sin(th)
        # Front (-1) tilts backward (-th around +X); Rear (+1) tilts forward (+th around +X)!
        return end_sgn * y_abs, z, end_sgn * th
    else:
        ds = s - (TAMB_L_VERT + TAMB_L_ARC)
        return end_sgn * (TAMB_Y_ARC - ds), TAMB_Z_ROOF, end_sgn * 0.5 * math.pi


# Exact 1D track curve for Left (side_sgn = +1) & Right (side_sgn = -1) 5-slat curved belly curtains!
# Flat sealed underside: |x| in [0.005, 0.296], z = 0.095 m (L_horiz = 0.291 m)
# Quarter-circle corner curve: R = 0.026 m -> center (|x| = 0.296, z = 0.121), L_arc = 0.0408 m -> ends at (|x| = 0.322, z = 0.121)
# Vertical recessed side-wall pocket: |x| = 0.322 m, z from 0.121 upward to 0.45 m (14mm clear of |x|=0.354 elevator rods!)
BELLY_X_START = 0.005
BELLY_Z_BOT   = 0.095
BELLY_R_ARC   = 0.026
BELLY_X_ARC   = 0.296
BELLY_Z_ARC   = BELLY_Z_BOT + BELLY_R_ARC     # 0.121
BELLY_X_WALL  = BELLY_X_ARC + BELLY_R_ARC     # 0.322
BELLY_L_HORIZ = BELLY_X_ARC - BELLY_X_START   # 0.291
BELLY_L_ARC   = 0.5 * math.pi * BELLY_R_ARC   # 0.0408


def belly_track_pose(s: float, side_sgn: float) -> tuple[float, float, float]:
    """Return (x, z, roll_y_rad) for Left (side_sgn=+1) or Right (side_sgn=-1) curved belly curtain slat."""
    if s <= BELLY_L_HORIZ:
        return side_sgn * (BELLY_X_START + s), BELLY_Z_BOT, 0.0
    elif s <= BELLY_L_HORIZ + BELLY_L_ARC:
        th = (s - BELLY_L_HORIZ) / BELLY_R_ARC
        x_abs = BELLY_X_ARC + BELLY_R_ARC * math.sin(th)
        z = BELLY_Z_ARC - BELLY_R_ARC * math.cos(th)
        return side_sgn * x_abs, z, -side_sgn * th
    else:
        ds = s - (BELLY_L_HORIZ + BELLY_L_ARC)
        return side_sgn * BELLY_X_WALL, BELLY_Z_ARC + ds, -side_sgn * 0.5 * math.pi


for sgn in (+1.0, -1.0):
    # Front & Rear vertical + curved + roof C-channel guide tracks (|x| = 0.300 m)
    for end_sgn in (-1.0, +1.0):
        _add_box(bm_tracks, (sgn * 0.300, end_sgn * TAMB_Y_END, 0.388), (0.010, 0.022, 0.590), bevel=0.002)
        for gi in range(10):
            s_mid = TAMB_L_VERT + (gi + 0.5) / 10.0 * TAMB_L_ARC
            gy, gz, gth = tambour_track_pose(s_mid, end_sgn)
            _add_box(bm_tracks, (sgn * 0.300, gy, gz), (0.010, 0.022, TAMB_L_ARC / 9.2), rot_eul=(gth, 0.0, 0.0))
    _add_box(bm_tracks, (sgn * 0.300, 0.0, TAMB_Z_ROOF), (0.010, 1.005, 0.020), bevel=0.002)

    # Recessed DOUBLE-RAIL vertical hardened-steel guide rods + central ball-screw INSIDE mid-sponson pocket (|x| = 0.354 m)!
    for y_rod in (-0.115, +0.115):
        _add_cyl(bm_tracks, (sgn * 0.354, y_rod, 0.360), 0.009, 0.530, segs=14, axis="Z")
    _add_cyl(bm_tracks, (sgn * 0.362, 0.0, 0.360), 0.011, 0.530, segs=16, axis="Z")
    _add_box(bm_tracks, (sgn * 0.358, 0.0, 0.625), (0.044, 0.260, 0.032), bevel=0.004)

    # Sculpted anodized suspension axle hubs connecting wheel-well bulkhead to wheel centers
    for y_ax in (-0.360, +0.360):
        _add_cyl(bm_tracks, (sgn * 0.392, y_ax, SPEC.wheel_radius), 0.042, 0.055, segs=18, axis="X")

# Brushed-titanium LiDAR optical bezel & FRONT-ONLY optical verification scanner lens bar (at y = -0.635 m!)
_add_cyl(bm_tracks, (0.0, 0.0, 0.826), 0.068, 0.012, segs=32, axis="Z")
_add_box(bm_tracks, (0.0, -0.635, 0.678), (0.150, 0.008, 0.022), bevel=0.002)  # front brow optical drop scanner

agv_tracks_obj = _bm_to_obj("AGV_tracks", bm_tracks, uv_rect=(0.26, 0.52, 0.48, 0.96), smooth=False)


# --- Part C: Synchronized Front & Rear 7-Slat Interlocking Armored Tambour Vault Doors (pid = 0) ---
N_SLATS    = 7
SLAT_H     = 0.070   # 7 * 0.072 = 0.504 m total coverage (z = 0.095 .. 0.602 m!)
SLAT_PITCH = 0.072
TAMB_TRAVEL = 0.680  # exact travel: slat 0 clears 0.64m ceiling -> roof flat, slat 6 stops at |y| = 0.044 m (88mm center gap!)
slat_objs = {}
for end_tag in ("F", "R"):
    slat_objs[end_tag] = []
    for si in range(N_SLATS):
        bm_sl = bmesh.new()
        _add_box(bm_sl, (0.0, 0.0, 0.0), (0.582, 0.015, SLAT_H), bevel=0.0025, segs=1)
        rib_y = -0.008 if end_tag == "F" else +0.008
        _add_box(bm_sl, (0.0, rib_y, 0.0), (0.550, 0.0035, 0.044), bevel=0.001)
        for sgn in (+1.0, -1.0):
            _add_cyl(bm_sl, (sgn * 0.296, 0.0, 0.0), 0.005, 0.018, segs=10, axis="X")
        slat_objs[end_tag].append(_bm_to_obj(f"AGV_slat_{end_tag}_{si}", bm_sl, uv_rect=(0.02, 0.52, 0.24, 0.96)))


# --- Part D: Left & Right 5-Slat Curved Side-Wall Tambour Belly Curtains (pid = 0) ---
N_BELLY    = 5
BELLY_W    = 0.056   # 5 * 0.058 = 0.290 m half-width per side -> 100% sealed underside in transit!
BELLY_PITCH = 0.058
BELLY_TRAVEL = 0.340  # glides cleanly around R=0.026 corner & tucks vertically inside side sponson pocket!
belly_objs = {}
for side_tag in ("L", "R"):
    belly_objs[side_tag] = []
    for bi in range(N_BELLY):
        bm_bs = bmesh.new()
        # Local slat along Y (length 1.12 m, width 0.056 m along X, thickness 0.010 m along Z)
        _add_box(bm_bs, (0.0, 0.0, 0.0), (BELLY_W, 1.120, 0.010), bevel=0.0015)
        belly_objs[side_tag].append(_bm_to_obj(f"AGV_belly_{side_tag}_{bi}", bm_bs, uv_rect=(0.02, 0.02, 0.24, 0.48)))


# --- Part E: Recessed Mid-Sponson Vertical Elevator Carriages & Telescoping Forged-Titanium L-Blades (pid = 1) ---
elev_objs = {}
blade_objs = {}
for side, sgn in (("L", +1.0), ("R", -1.0)):
    bm_ev = bmesh.new()
    _add_box(bm_ev, (sgn * 0.356, 0.0, +0.065), (0.048, 0.260, 0.145), bevel=0.004)
    for y_rod in (-0.115, +0.115):
        _add_cyl(bm_ev, (sgn * 0.354, y_rod, +0.065), 0.015, 0.155, segs=14, axis="Z")
    elev_objs[side] = _bm_to_obj(f"AGV_elev_{side}", bm_ev, uv_rect=(0.26, 0.52, 0.48, 0.96))

    bm_bl = bmesh.new()
    _add_box(bm_bl, (sgn * 0.269, 0.0, -0.005), (0.068, 0.265, 0.010), bevel=0.0015)   # 1cm forged support blade
    _add_box(bm_bl, (sgn * 0.282, 0.0, +0.058), (0.028, 0.255, 0.116), bevel=0.003)    # vertical side grip jaw
    _add_box(bm_bl, (sgn * 0.322, 0.0, +0.040), (0.054, 0.180, 0.036), bevel=0.002)    # telescoping horizontal bar
    blade_objs[side] = _bm_to_obj(f"AGV_blade_{side}", bm_bl, uv_rect=(0.26, 0.52, 0.48, 0.96))


# --- Part F: 4 Rugged 13" Knobby Pneumatic Wheels + Brushed-Titanium 6-Lug Hubs ---
def _make_wheel_pair(tag: str, side_sgn: float):
    r_o = SPEC.wheel_radius
    w_t = 0.112
    bm_t = bmesh.new()
    _add_cyl(bm_t, (0.0, 0.0, 0.0), r_o - 0.010, w_t, segs=32, axis="X")
    _add_cyl(bm_t, (0.0, 0.0, 0.0), r_o - 0.016, w_t + 0.006, segs=32, axis="X")
    n_lugs = 24
    for li in range(n_lugs):
        a = 2.0 * math.pi * li / n_lugs
        ly = (r_o - 0.006) * math.cos(a)
        lz = (r_o - 0.006) * math.sin(a)
        rot_x = a + math.pi * 0.5
        for sx_off in (-0.030, +0.030):
            _add_box(bm_t, (sx_off, ly, lz), (0.040, 0.024, 0.014), bevel=0.002, rot_eul=(rot_x, 0.0, 0.0))
        _add_box(bm_t, (0.0, ly, lz), (0.022, 0.018, 0.013), bevel=0.002, rot_eul=(rot_x + 0.12, 0.0, 0.0))
    o_tire = _bm_to_obj(f"AGV_whl_{tag}_tire", bm_t, uv_rect=(0.02, 0.02, 0.24, 0.48))

    bm_h = bmesh.new()
    _add_cyl(bm_h, (side_sgn * 0.048, 0.0, 0.0), 0.094, 0.014, segs=28, axis="X")
    _add_cyl(bm_h, (side_sgn * 0.056, 0.0, 0.0), 0.058, 0.016, segs=24, axis="X")
    _add_cyl(bm_h, (side_sgn * 0.066, 0.0, 0.0), 0.028, 0.014, segs=18, axis="X")
    for bi in range(6):
        ba = 2.0 * math.pi * bi / 6.0
        _add_cyl(bm_h, (side_sgn * 0.064, 0.044 * math.cos(ba), 0.044 * math.sin(ba)), 0.007, 0.014, segs=8, axis="X")
    o_hub = _bm_to_obj(f"AGV_whl_{tag}_hub", bm_h, uv_rect=(0.26, 0.52, 0.48, 0.96), smooth=True)
    return o_tire, o_hub


whl_objs = {}
for wtag, wsgn in (("FL", +1.0), ("FR", -1.0), ("RL", +1.0), ("RR", -1.0)):
    whl_objs[wtag] = _make_wheel_pair(wtag, wsgn)


# --- Part G: Architectural Wrap-Around Amber LED Horizon Slits + Internal Vault Ceiling Downlight (pid = 3) ---
bm_led = bmesh.new()
for sgn in (+1.0, -1.0):
    _add_box(bm_led, (sgn * 0.364, -0.628, 0.710), (0.142, 0.010, 0.012), bevel=0.002)
    _add_box(bm_led, (sgn * 0.439, -0.570, 0.710), (0.010, 0.118, 0.012), bevel=0.002)
    _add_box(bm_led, (sgn * 0.364, +0.628, 0.710), (0.142, 0.010, 0.012), bevel=0.002)
    _add_box(bm_led, (sgn * 0.439, +0.570, 0.710), (0.010, 0.118, 0.012), bevel=0.002)
# Internal vault ceiling linear LED strip (hidden in transit behind closed front+rear tambour doors, glows when arch opens!)
_add_box(bm_led, (0.0, 0.0, 0.638), (0.380, 0.030, 0.006), bevel=0.001)
agv_leds_obj = _bm_to_obj("AGV_leds", bm_led, uv_rect=(0.26, 0.02, 0.48, 0.48))


# ------------------------------------------------------------------ 5. Build Shared 2K PBR Textures
TEX_W, TEX_H = 2048, 1024
alb = np.zeros((TEX_H, TEX_W, 3), dtype=np.float32)
orm = np.zeros((TEX_H, TEX_W, 3), dtype=np.float32)
nrm = np.zeros((TEX_H, TEX_W, 3), dtype=np.float32)
nrm[:, :, 0] = 0.5; nrm[:, :, 1] = 0.5; nrm[:, :, 2] = 1.0

rng = np.random.default_rng(77)
yy, xx = np.mgrid[0:TEX_H, 0:TEX_W].astype(np.float32)
fine_grain = rng.normal(0.0, 0.010, (TEX_H, TEX_W)).astype(np.float32)
brush_x = np.sin(yy * 0.72) * 0.015 + rng.normal(0.0, 0.009, (TEX_H, 1)).astype(np.float32)

fg_lb = fine_grain[:512, :512]
alb[:512, :512] = np.clip(np.stack([0.098 + fg_lb, 0.102 + fg_lb, 0.110 + fg_lb], axis=-1), 0.04, 0.22)
orm[:512, :512, 0] = 1.0; orm[:512, :512, 1] = 0.56; orm[:512, :512, 2] = 0.30

fg_lt = fine_grain[512:, :512]
alb[512:, :512] = np.clip(np.stack([0.082 + fg_lt, 0.086 + fg_lt, 0.094 + fg_lt], axis=-1), 0.03, 0.18)
orm[512:, :512, 0] = 1.0; orm[512:, :512, 1] = 0.48; orm[512:, :512, 2] = 0.38

bx_mt = brush_x[512:, :512]
alb[512:, 512:1024] = np.clip(np.stack([0.52 + bx_mt, 0.54 + bx_mt, 0.57 + bx_mt], axis=-1), 0.32, 0.74)
orm[512:, 512:1024, 0] = 1.0; orm[512:, 512:1024, 1] = 0.28; orm[512:, 512:1024, 2] = 0.88

alb[:512, 512:1024] = np.array([0.96, 0.60, 0.14], dtype=np.float32)
orm[:512, 512:1024, 0] = 1.0; orm[:512, 512:1024, 1] = 0.18; orm[:512, 512:1024, 2] = 0.05

cdiff_p = act_dir / "mpfb" / "courier_diffuse.jpg"
cpbr_p  = act_dir / "mpfb" / "courier_pbr.jpg"
if cdiff_p.exists():
    im_cd = bpy.data.images.load(str(cdiff_p))
    w0, h0 = im_cd.size
    arr_cd = np.empty(w0 * h0 * 4, np.float32); im_cd.pixels.foreach_get(arr_cd)
    arr_cd = arr_cd.reshape(h0, w0, 4)[:, :, :3]
    yi = np.clip((np.linspace(0, h0 - 1, TEX_H)).astype(np.int32), 0, h0 - 1)
    xi = np.clip((np.linspace(0, w0 - 1, TEX_W // 2)).astype(np.int32), 0, w0 - 1)
    alb[:, 1024:] = arr_cd[yi[:, None], xi[None, :]]
    bpy.data.images.remove(im_cd)
else:
    alb[:, 1024:] = np.array([0.075, 0.080, 0.088], dtype=np.float32)

if cpbr_p.exists():
    im_cp = bpy.data.images.load(str(cpbr_p))
    w0, h0 = im_cp.size
    arr_cp = np.empty(w0 * h0 * 4, np.float32); im_cp.pixels.foreach_get(arr_cp)
    arr_cp = arr_cp.reshape(h0, w0, 4)[:, :, :3]
    yi = np.clip((np.linspace(0, h0 - 1, TEX_H)).astype(np.int32), 0, h0 - 1)
    xi = np.clip((np.linspace(0, w0 - 1, TEX_W // 2)).astype(np.int32), 0, w0 - 1)
    orm[:, 1024:] = arr_cp[yi[:, None], xi[None, :]]
    bpy.data.images.remove(im_cp)
else:
    orm[:, 1024:, 0] = 1.0; orm[:, 1024:, 1] = 0.55; orm[:, 1024:, 2] = 0.15


def _save_tex(arr_rgb: np.ndarray, out_path: Path, is_srgb: bool, fmt: str = "PNG"):
    h, w, _ = arr_rgb.shape
    rgba = np.concatenate([np.clip(arr_rgb, 0.0, 1.0), np.ones((h, w, 1), np.float32)], axis=-1)
    im = bpy.data.images.new(out_path.name, width=w, height=h, alpha=False)
    im.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    im.pixels.foreach_set(rgba.ravel())
    sc_t = bpy.context.scene
    sc_t.view_settings.view_transform = "Raw"
    sc_t.render.image_settings.file_format = fmt
    sc_t.render.image_settings.color_mode = "RGB"
    if fmt == "JPEG":
        sc_t.render.image_settings.quality = 92
    im.save_render(str(out_path))
    bpy.data.images.remove(im)


alb_path = bundle_dir / f"actor_{actor_id}_albedo.jpg"
orm_path = bundle_dir / f"actor_{actor_id}_orm.png"
nrm_path = bundle_dir / f"actor_{actor_id}_normal.png"
_save_tex(alb, alb_path, is_srgb=True, fmt="JPEG")
_save_tex(orm, orm_path, is_srgb=False, fmt="PNG")
_save_tex(nrm, nrm_path, is_srgb=False, fmt="PNG")
print(f"[vault-tex] baked 2K stealth AGV + 4U case PBR atlases -> {alb_path.name}", flush=True)


# ------------------------------------------------------------------ 6. Unified Mesh Registry & Vertex Metadata (pid 0..3!)
all_parts = [
    (agv_shell_obj,   0, 0.90),
    (agv_fend_obj,    0, 0.92),
    (agv_tracks_obj,  1, 0.94),
    (elev_objs["L"],  1, 0.92),
    (elev_objs["R"],  1, 0.92),
    (blade_objs["L"], 1, 0.94),
    (blade_objs["R"], 1, 0.94),
    (agv_leds_obj,    3, 1.00),
    (cases_obj,       2, 0.88),
]
for end_tag in ("F", "R"):
    for sl_o in slat_objs[end_tag]:
        all_parts.append((sl_o, 0, 0.92))
for side_tag in ("L", "R"):
    for bs_o in belly_objs[side_tag]:
        all_parts.append((bs_o, 0, 0.82))
for wtag in ("FL", "FR", "RL", "RR"):
    all_parts.append((whl_objs[wtag][0], 0, 0.84))
    all_parts.append((whl_objs[wtag][1], 1, 0.96))

tris_list, uvs_list, pids_list, aos_list = [], [], [], []
rigid_local = {}
obj_meta = []
v_off = 0

for obj, pid, base_ao in all_parts:
    me = obj.data
    me.calc_loop_triangles()
    nv = len(me.vertices)
    co_loc = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co_loc)
    co_loc = co_loc.reshape(nv, 3).astype(np.float64)
    rigid_local[obj.name] = co_loc

    lt_v = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", lt_v)
    tris_list.append(lt_v.reshape(-1, 3) + v_off)

    uv_arr = np.zeros((nv, 2), dtype=np.float32)
    if me.uv_layers.active:
        uv_d = me.uv_layers.active.data
        for poly in me.polygons:
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                u_val, v_val = uv_d[li].uv
                if obj is cases_obj:
                    uv_arr[vi] = (0.50 + 0.50 * float(u_val), 1.0 - float(v_val))
                else:
                    uv_arr[vi] = (float(u_val), 1.0 - float(v_val))
    uvs_list.append(uv_arr)
    pids_list.append(np.full(nv, pid, dtype=np.uint32))
    aos_list.append(np.full(nv, base_ao, dtype=np.float32))
    obj_meta.append((obj, pid, nv))
    v_off += nv

tris_all = np.vstack(tris_list).astype(np.uint32)
uvs_all  = np.vstack(uvs_list).astype(np.float32)
pids_all = np.concatenate(pids_list).astype(np.uint32)
aos_all  = np.concatenate(aos_list).astype(np.float32)
N_VERTS, N_TRIS = v_off, len(tris_all)
print(f"[vault-mesh] unified Pass-Through Dual-Tambour AGV: {N_VERTS} verts, {N_TRIS} tris", flush=True)


# ------------------------------------------------------------------ 7. Articulated Kinematics + Automated Zero-Clash Verifier!
def bay_point_to_mat(pos_bay: np.ndarray, yaw_bay: float) -> Matrix:
    fwd = np.array([math.sin(yaw_bay), 0.0, math.cos(yaw_bay)], dtype=np.float64)
    lft = np.array([math.cos(yaw_bay), 0.0, -math.sin(yaw_bay)], dtype=np.float64)
    up  = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return Matrix((
        (lft[0], -fwd[0], up[0], pos_bay[0]),
        (lft[1], -fwd[1], up[1], pos_bay[1]),
        (lft[2], -fwd[2], up[2], pos_bay[2]),
        (0.0,     0.0,    0.0,   1.0),
    ))


def mat4_apply(M: Matrix, pts: np.ndarray) -> np.ndarray:
    R = np.array(M.to_3x3(), dtype=np.float64)
    t = np.array(M.translation, dtype=np.float64)
    return pts @ R.T + t


def bay_pts_to_cam(pts_bay: np.ndarray) -> np.ndarray:
    return (pts_bay @ B_BAY.T + ORIGIN_BAY).astype(np.float32)


clash_stats = {
    "min_front_rear_door_gap_mm": 9999.0,
    "min_slat_to_lidar_bridge_mm": 9999.0,
    "min_belly_to_elev_rods_mm": 9999.0,
    "min_blade_to_outer_armor_mm": 9999.0,
    "min_tunnel_side_clear_mm": 9999.0,
    "min_tunnel_roof_clear_mm": 9999.0,
}


def eval_agv_frame_bay(ks: int, check_clashes: bool = False) -> np.ndarray:
    M_agv = bay_point_to_mat(np.array([agv_xz[ks, 0], 0.0, agv_xz[ks, 1]]), float(agv_yaw[ks]))
    d_op_u = float(door_open[ks])
    b_op_u = float(belly_open[ks])
    ez_v   = float(elev_vis_z[ks])
    co_u   = float(clamp_open[ks])

    # 1. Synchronized Front & Rear 7-slat interlocking armored tambour doors!
    M_slats = {}
    max_front_y = -9.0
    min_rear_y  = +9.0
    for end_tag, end_sgn in (("F", -1.0), ("R", +1.0)):
        for si in range(N_SLATS):
            s_pos = 0.036 + si * SLAT_PITCH + TAMB_TRAVEL * d_op_u
            sy, sz, sth = tambour_track_pose(s_pos, end_sgn)
            M_slats[f"AGV_slat_{end_tag}_{si}"] = M_agv @ Matrix.Translation((0.0, sy, sz)) @ Matrix.Rotation(sth, 4, "X")
            if check_clashes:
                slat_top_z = sz + 0.0075 * abs(math.sin(sth)) + 0.5 * SLAT_H * abs(math.cos(sth))
                if abs(sy) <= 0.14 and abs(sth) > 1.3:
                    clash_stats["min_slat_to_lidar_bridge_mm"] = min(clash_stats["min_slat_to_lidar_bridge_mm"], (0.782 - slat_top_z) * 1000.0)
                if end_sgn < 0:
                    max_front_y = max(max_front_y, sy + 0.5 * SLAT_H * abs(math.sin(sth)))
                else:
                    min_rear_y = min(min_rear_y, sy - 0.5 * SLAT_H * abs(math.sin(sth)))
    if check_clashes:
        clash_stats["min_front_rear_door_gap_mm"] = min(clash_stats["min_front_rear_door_gap_mm"], (min_rear_y - max_front_y) * 1000.0)

    # 2. Left & Right 5-slat curved side-wall tambour belly curtains!
    M_belly = {}
    for side_tag, side_sgn in (("L", +1.0), ("R", -1.0)):
        for bi in range(N_BELLY):
            s_b = 0.028 + bi * BELLY_PITCH + BELLY_TRAVEL * b_op_u
            bx, bz, broll = belly_track_pose(s_b, side_sgn)
            M_belly[f"AGV_belly_{side_tag}_{bi}"] = M_agv @ Matrix.Translation((bx, 0.0, bz)) @ Matrix.Rotation(broll, 4, "Y")
            if check_clashes and abs(broll) > 1.3:
                # Vertical curtain outer face is |bx| + 0.005; vertical elevator rods inner edge is 0.354 - 0.009 = 0.345!
                clash_stats["min_belly_to_elev_rods_mm"] = min(
                    clash_stats["min_belly_to_elev_rods_mm"], (0.345 - (abs(bx) + 0.005)) * 1000.0
                )

    # 3. Recessed mid-sponson vertical double-rail elevator carriages + telescoping forged-titanium L-blades!
    M_elev = {
        "AGV_elev_L": M_agv @ Matrix.Translation((0.0, 0.0, ez_v)),
        "AGV_elev_R": M_agv @ Matrix.Translation((0.0, 0.0, ez_v)),
    }
    lat_shift = SPEC.clamp_retract_m * co_u
    M_blade = {
        "AGV_blade_L": M_agv @ Matrix.Translation((+lat_shift, 0.0, ez_v)),
        "AGV_blade_R": M_agv @ Matrix.Translation((-lat_shift, 0.0, ez_v)),
    }
    if check_clashes:
        clash_stats["min_blade_to_outer_armor_mm"] = min(
            clash_stats["min_blade_to_outer_armor_mm"], (0.438 - (0.349 + lat_shift)) * 1000.0
        )

    # 4. 4 independent differential-drive knobby wheels (axles at y = +/- 0.360 m, |x| = 0.455 m)
    wL = float(mj["wheel_ang_L"][ks])
    wR = float(mj["wheel_ang_R"][ks])
    M_whl = {
        "FL": M_agv @ Matrix.Translation((+SPEC.wheel_half_track, -0.360, SPEC.wheel_radius)) @ Matrix.Rotation(-wL, 4, "X"),
        "FR": M_agv @ Matrix.Translation((-SPEC.wheel_half_track, -0.360, SPEC.wheel_radius)) @ Matrix.Rotation(-wR, 4, "X"),
        "RL": M_agv @ Matrix.Translation((+SPEC.wheel_half_track, +0.360, SPEC.wheel_radius)) @ Matrix.Rotation(-wL, 4, "X"),
        "RR": M_agv @ Matrix.Translation((-SPEC.wheel_half_track, +0.360, SPEC.wheel_radius)) @ Matrix.Rotation(-wR, 4, "X"),
    }

    # 5. Exact MuJoCo 6-DOF rigid-body 4U server cases transform!
    R_c = mj["cargo_mat3_bay"][ks]
    t_c = mj["cargo_pos_bay"][ks]

    if check_clashes and (T2 <= ks / FPS_SIM <= T3):
        M_inv = M_agv.inverted()
        c_loc = M_inv @ Vector(t_c)
        if -0.60 <= c_loc.y <= +0.60:
            side_clr = (SPEC.tunnel_half_w - (abs(c_loc.x) + SPEC.case_half_w)) * 1000.0
            roof_clr = (SPEC.tunnel_roof_z - (c_loc.z + SPEC.case_half_h)) * 1000.0
            clash_stats["min_tunnel_side_clear_mm"] = min(clash_stats["min_tunnel_side_clear_mm"], side_clr)
            clash_stats["min_tunnel_roof_clear_mm"] = min(clash_stats["min_tunnel_roof_clear_mm"], roof_clr)

    parts_bay = []
    for obj, base_pid, nv in obj_meta:
        nm = obj.name
        pts = rigid_local[nm]
        if nm in ("AGV_shell", "AGV_fenders", "AGV_tracks", "AGV_leds"):
            parts_bay.append(mat4_apply(M_agv, pts))
        elif nm in M_slats:
            parts_bay.append(mat4_apply(M_slats[nm], pts))
        elif nm in M_belly:
            parts_bay.append(mat4_apply(M_belly[nm], pts))
        elif nm in M_elev:
            parts_bay.append(mat4_apply(M_elev[nm], pts))
        elif nm in M_blade:
            parts_bay.append(mat4_apply(M_blade[nm], pts))
        elif nm == "Courier_cases":
            parts_bay.append(pts @ R_c.T + t_c)
        elif nm.startswith("AGV_whl_"):
            wtag = nm.split("_")[2]
            parts_bay.append(mat4_apply(M_whl[wtag], pts))
        else:
            raise RuntimeError(f"Unhandled AGV part: {nm}")
    return np.vstack(parts_bay)


# ------------------------------------------------------------------ 8. Bake Unified ACT2 Binary + Run Strict Zero-Clash Audit!
bounds_arr  = np.zeros((N_FRAMES, 6), dtype=np.float32)
anchors_arr = np.zeros((N_FRAMES, 16), dtype=np.float32)
frames_u32  = np.zeros((N_FRAMES, N_VERTS, 2), dtype=np.uint32)

K_SNAPS = {
    "sealed":    int(round((T1 + 0.02) * FPS)),   # 100% sealed tamper-proof vault inside bay
    "arch_open": int(round((T1 + 0.95) * FPS)),   # BOTH tambour doors open -> 4U cases visibly floating 22cm up!
    "lowered":   int(round((T1 + 2.70) * FPS)),   # 4U cases lowered 22cm -> 0cm onto floor, blades retracted!
    "unveil_m":  int(round((T2 + 0.95) * FPS)),   # mid straddle pull-back unveiling the 4U cases!
    "unveiled":  int(round((T3 + 0.05) * FPS)),   # AGV cleanly clear in front of stationary 4U stack!
    "point_o":   int(round(T5 * FPS)),            # crisp pause at point `o` (>1.0m clear of door-opener)
    "exit":      int(round((T6 + 1.35) * FPS)),   # dead-straight exit left behind brick wall
}
proof_snaps = {}

for k in range(N_FRAMES):
    ks = k * SUB
    pos_bay = eval_agv_frame_bay(ks, check_clashes=True)
    if k in K_SNAPS.values():
        proof_snaps[k] = pos_bay.copy()

    pos_cam = bay_pts_to_cam(pos_bay)
    nrm_cam = compute_vertex_normals(pos_cam, tris_all)

    bmin = pos_cam.min(axis=0)
    bspan = np.maximum(pos_cam.max(axis=0) - bmin, 1e-4)
    q = np.clip(np.round((pos_cam - bmin) / bspan * 65535.0), 0, 65535).astype(np.uint32)
    ox, oy = oct_encode(nrm_cam)

    bounds_arr[k, :3] = bmin
    bounds_arr[k, 3:] = bspan
    frames_u32[k, :, 0] = q[:, 0] | (q[:, 1] << 16)
    frames_u32[k, :, 1] = q[:, 2] | (ox.astype(np.uint32) << 16) | (oy.astype(np.uint32) << 24)

    yw = float(agv_yaw[ks])
    fwd = np.array([math.sin(yw), 0.0, math.cos(yw)], dtype=np.float64)
    lft = np.array([math.cos(yw), 0.0, -math.sin(yw)], dtype=np.float64)
    ctr_bay = np.array([agv_xz[ks, 0], 0.0, agv_xz[ks, 1]], dtype=np.float64)
    # anchors[0:3] = Internal belly-vault ceiling downlight center (powers live vault inspection glow when open!)
    vault_led_bay = ctr_bay + np.array([0.0, 0.635, 0.0])
    # anchors[4:7] = FRONT-ONLY optical verification scanner emitter (strictly at nose y_local=-0.64m facing -z!)
    flash_bay = ctr_bay + fwd * 0.645 + np.array([0.0, 0.675, 0.0])
    wL_bay = ctr_bay + lft * SPEC.wheel_half_track
    wR_bay = ctr_bay - lft * SPEC.wheel_half_track

    anchors_arr[k, 0:3]   = bay_pts_to_cam(vault_led_bay[None, :])[0]
    anchors_arr[k, 3]     = yw
    anchors_arr[k, 4:7]   = bay_pts_to_cam(flash_bay[None, :])[0]
    anchors_arr[k, 7]     = float(flash_pwr[ks])
    anchors_arr[k, 8:11]  = bay_pts_to_cam(wL_bay[None, :])[0]
    anchors_arr[k, 11]    = float(led_pulse[ks])
    anchors_arr[k, 12:15] = bay_pts_to_cam(wR_bay[None, :])[0]
    anchors_arr[k, 15]    = float(door_open[ks])  # drives internal vault downlight smoothly as doors open/close!

    if k % 100 == 0 or k == N_FRAMES - 1:
        cp = mj["cargo_pos_bay"][ks]
        print(f"  [bake] frame {k:3d}/{N_FRAMES - 1} (t={k/FPS:5.2f}s) agv=({agv_xz[ks,0]:+.2f},{agv_xz[ks,1]:+.2f}) door={door_open[ks]:.2f} cargo=({cp[0]:+.2f},{cp[1]:.2f},{cp[2]:+.2f}) flash={flash_pwr[ks]:.2f}", flush=True)

print(f"[vault-clash-audit] ALL-FRAME CLEARANCES (mm): { {k: round(v, 2) for k, v in clash_stats.items()} }", flush=True)
assert clash_stats["min_front_rear_door_gap_mm"] >= 20.0, f"Front & rear tambour doors collide! ({clash_stats['min_front_rear_door_gap_mm']:.1f}mm)"
assert clash_stats["min_slat_to_lidar_bridge_mm"] >= 8.0, f"Tambour slats hit LiDAR bridge! ({clash_stats['min_slat_to_lidar_bridge_mm']:.1f}mm)"
assert clash_stats["min_belly_to_elev_rods_mm"] >= 8.0, f"Belly curtain hits elevator rods! ({clash_stats['min_belly_to_elev_rods_mm']:.1f}mm)"
assert clash_stats["min_blade_to_outer_armor_mm"] >= 10.0, f"L-blade pokes outer armor! ({clash_stats['min_blade_to_outer_armor_mm']:.1f}mm)"
assert clash_stats["min_tunnel_side_clear_mm"] >= 30.0, f"Tunnel side hits cargo! ({clash_stats['min_tunnel_side_clear_mm']:.1f}mm)"
assert clash_stats["min_tunnel_roof_clear_mm"] >= 200.0, f"Tunnel roof hits cargo! ({clash_stats['min_tunnel_roof_clear_mm']:.1f}mm)"

stat_u32 = np.zeros((N_VERTS, 3), dtype=np.uint32)
qu = np.clip(np.round(uvs_all[:, 0] * 65535.0), 0, 65535).astype(np.uint32)
qv = np.clip(np.round(uvs_all[:, 1] * 65535.0), 0, 65535).astype(np.uint32)
stat_u32[:, 0] = qu | (qv << 16)
stat_u32[:, 1] = 28 | (30 << 8) | (34 << 16) | (210 << 24)
qao = np.clip(np.round(aos_all * 255.0), 0, 255).astype(np.uint32)
stat_u32[:, 2] = qao | ((pids_all & 0xFF) << 8)

dur_s = float((N_FRAMES - 1) / FPS)
bin_path = bundle_dir / f"actor_{actor_id}.bin"
header = struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, N_FRAMES, float(FPS), dur_s, 1, 0)
with open(bin_path, "wb") as fp:
    fp.write(header)
    fp.write(tris_all.astype("<u4").tobytes())
    fp.write(stat_u32.astype("<u4").tobytes())
    fp.write(bounds_arr.astype("<f4").tobytes())
    fp.write(anchors_arr.astype("<f4").tobytes())
    fp.write(frames_u32.astype("<u4").tobytes())

mb_sz = bin_path.stat().st_size / (1024 * 1024)
print(f"[ACT2] WROTE {bin_path} ({mb_sz:.2f} MB, {N_VERTS}v/{N_TRIS}t, {N_FRAMES}f @ {FPS:.1f}fps = {dur_s:.2f}s)", flush=True)

kin_frames = []
for ks in range(N_SIM):
    kin_frames.append({
        "f": ks,
        "t": round(ks / FPS_SIM, 4),
        "agv_xz": [round(float(agv_xz[ks, 0]), 4), round(float(agv_xz[ks, 1]), 4)],
        "yaw_deg": round(math.degrees(float(agv_yaw[ks])), 2),
        "door_open": round(float(door_open[ks]), 3),
        "belly_open": round(float(belly_open[ks]), 3),
        "wheel_lat_slip_mm": round(float(mj["lat_slip_mm"][ks]), 4),
        "cargo_pos_bay": [round(float(v), 4) for v in mj["cargo_pos_bay"][ks]],
        "cargo_bottom_mm": round(float(mj["cargo_bottom_y"][ks] * 1000.0), 2),
        "cargo_pitch_deg": round(float(mj["cargo_pitch_deg"][ks]), 2),
        "flash": round(float(flash_pwr[ks]), 3),
    })
(act_dir / "kinematics.json").write_text(json.dumps({
    "actor_id": actor_id,
    "kind": "machine",
    "design": "pass_through_dual_tambour_straddle_belly_vault_agv",
    "fps": FPS_SIM,
    "duration_s": dur_s,
    "n_frames": N_SIM,
    "t_garage_offset": GARAGE_OFFSET_S,
    "shutter_sealed_s": SHUTTER_SEALED_S,
    "wheeled_prop_telemetry": mj_tel,
    "clash_audit_mm": {k: round(v, 2) for k, v in clash_stats.items()},
    "frames": kin_frames,
}, indent=1))

t_close_approx = GARAGE_OFFSET_S + 22.10
bjson.setdefault("events", {})
bjson["events"][actor_id] = {
    "id": actor_id,
    "kind": "actor",
    "courier": True,
    "persistent": False,
    "loop": False,
    "file": bin_path.name,
    "textures": {
        "albedo": f"actor_{actor_id}_albedo.jpg",
        "normal": f"actor_{actor_id}_normal.png",
        "orm": f"actor_{actor_id}_orm.png",
    },
    "verts": int(N_VERTS),
    "tris": int(N_TRIS),
    "frames": int(N_FRAMES),
    "fps": float(FPS),
    "duration_s": round(dur_s, 3),
    "label": "Alley pass-through belly-vault delivery AGV",
    "hotkey": "0",
    "url_param": "courier",
    "lead_s": 0,
    "couples": [
        {"id": "alley_garage",     "offset_s": round(GARAGE_OFFSET_S, 2)},
        {"id": "interior_stutter", "offset_s": round(t_close_approx + 28.0, 2)},
        {"id": "sign_stutter",     "offset_s": round(t_close_approx + 28.4, 2)},
    ],
    "schedule": {
        "mode": "ambient",
        "period_s": 720,
        "offset_s": 210,
        "jitter_s": 360,
        "salt": 409,
    },
    "tags": ["alley", "agv", "anymachine", "pass-through-vault", "hardware", "delivery"],
}
bjson_path.write_text(json.dumps(bjson, indent=1, allow_nan=False) + "\n")
print(f"[bundle] registered Pass-Through Straddle Belly-Vault AGV '{actor_id}' ({dur_s:.2f}s > shutter_sealed {SHUTTER_SEALED_S:.2f}s!)", flush=True)


# ------------------------------------------------------------------ 9. Render AnyMachine 6-View Studio Lookdev + 3-View Delivery Proof Sheets!
bpy.ops.wm.read_homefile(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "GPU"
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "CUDA")
except Exception:
    sc.cycles.device = "CPU"
sc.cycles.samples = 24
sc.cycles.use_denoising = True
sc.view_settings.view_transform = "AgX"
sc.render.resolution_x = 480
sc.render.resolution_y = 360
sc.render.image_settings.file_format = "PNG"

w_nt = bpy.data.worlds.new("W"); sc.world = w_nt; w_nt.use_nodes = True
w_nt.node_tree.nodes["Background"].inputs["Color"].default_value = (0.20, 0.21, 0.22, 1.0)
w_nt.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.15

bpy.ops.mesh.primitive_plane_add(size=80.0, location=(0, 0, 0))
gp = bpy.context.active_object
gm = bpy.data.materials.new("G"); gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.18, 0.185, 0.19, 1.0)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.85
gp.data.materials.append(gm)

disp_me = bpy.data.meshes.new("Disp")
disp_me.from_pydata(np.zeros((N_VERTS, 3)), [], tris_all.tolist())
uv_l = disp_me.uv_layers.new(name="UVMap")
for poly in disp_me.polygons:
    for li in poly.loop_indices:
        vi = disp_me.loops[li].vertex_index
        uv_l.data[li].uv = (float(uvs_all[vi, 0]), 1.0 - float(uvs_all[vi, 1]))
disp_o = bpy.data.objects.new("Disp", disp_me)
bpy.context.scene.collection.objects.link(disp_o)

u_mat = bpy.data.materials.new("P"); u_mat.use_nodes = True
nt = u_mat.node_tree; nt.nodes.clear()
out_n = nt.nodes.new("ShaderNodeOutputMaterial"); bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
ta = nt.nodes.new("ShaderNodeTexImage"); im_a = bpy.data.images.load(str(alb_path)); im_a.colorspace_settings.name = "sRGB"; ta.image = im_a
nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
to = nt.nodes.new("ShaderNodeTexImage"); im_o = bpy.data.images.load(str(orm_path)); im_o.colorspace_settings.name = "Non-Color"; to.image = im_o
sep = nt.nodes.new("ShaderNodeSeparateColor"); nt.links.new(to.outputs["Color"], sep.inputs["Color"])
nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
disp_o.data.materials.append(u_mat)

ld = bpy.data.lights.new("K", type="SUN"); ld.energy = 3.8; ld.color = (1.0, 0.96, 0.90)
lo = bpy.data.objects.new("K", ld); bpy.context.scene.collection.objects.link(lo)
lo.rotation_euler = Euler((math.radians(44), math.radians(22), math.radians(-38)), "XYZ")

lf = bpy.data.lights.new("F", type="AREA"); lf.energy = 80.0; lf.size = 2.0
lfo = bpy.data.objects.new("F", lf); bpy.context.scene.collection.objects.link(lfo)
lfo.location = (-0.50, -0.90, 0.65)
lfo.rotation_euler = (Vector((-0.50, 0.74, 0.35)) - lfo.location).to_track_quat("-Z", "Y").to_euler()

cd = bpy.data.cameras.new("C"); cd.lens = 45.0
co = bpy.data.objects.new("C", cd); bpy.context.scene.collection.objects.link(co)
sc.camera = co


def _render_tile(kp: int, cam_loc: Vector, cam_tgt: Vector, lens: float, tag: str):
    pb = proof_snaps[kp]
    bl_co = np.stack([pb[:, 0], -pb[:, 2], pb[:, 1]], axis=-1).astype(np.float32)
    disp_me.vertices.foreach_set("co", bl_co.ravel())
    disp_me.update()
    cd.lens = lens
    co.location = cam_loc
    co.rotation_euler = (cam_tgt - cam_loc).to_track_quat("-Z", "Y").to_euler()
    tp = act_dir / f"agv_{tag}.png"
    sc.render.filepath = str(tp)
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(tp))
    arr = np.empty(480 * 360 * 4, np.float32)
    im.pixels.foreach_get(arr)
    bpy.data.images.remove(im)
    return arr.reshape(360, 480, 4)[::-1, :, :3].copy()


def _save_grid(rows_list, out_jpg: Path):
    grid = np.concatenate([np.concatenate(r, axis=1) for r in rows_list], axis=0)
    H, W = grid.shape[:2]
    rgba = np.concatenate([grid, np.ones((H, W, 1), np.float32)], axis=-1)
    im_out = bpy.data.images.new("_g", width=W, height=H, alpha=False)
    im_out.colorspace_settings.name = "Non-Color"
    im_out.pixels.foreach_set(rgba[::-1].ravel())
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.quality = 92
    im_out.save_render(str(out_jpg))
    bpy.data.images.remove(im_out)
    sc.view_settings.view_transform = "AgX"
    sc.render.image_settings.file_format = "PNG"


# Sheet 1: 6-View AnyMachine Studio Proof:
#   Row A: Sealed Transit 3/4, Side Profile, Pass-Through Arch Open (4U cases suspended 22cm up!)
#   Row B: Cases Lowered 22cm -> 0cm (straight through open rear arch!), Straddle Unveil 3/4, Mechanism Close-Up!
ks_se = K_SNAPS["sealed"]
ks_op = K_SNAPS["arch_open"]
ks_lo = K_SNAPS["lowered"]
ks_um = K_SNAPS["unveil_m"]
cx0, cy0 = float(agv_xz[ks_se * SUB, 0]), float(-agv_xz[ks_se * SUB, 1])
cxm, cym = float(agv_xz[ks_um * SUB, 0]), float(-agv_xz[ks_um * SUB, 1])

row_a = [
    _render_tile(ks_se, Vector((cx0 - 1.40, cy0 + 1.45, 1.02)), Vector((cx0, cy0, 0.40)), 48.0, "s_sealed_3q"),
    _render_tile(ks_se, Vector((cx0 - 2.30, cy0,        0.48)), Vector((cx0, cy0, 0.40)), 55.0, "s_sealed_side"),
    # Camera-facing rear view right as BOTH tambour doors open -> 4U cases suspended 22cm above floor!
    _render_tile(ks_op, Vector((cx0 - 0.18, cy0 - 1.95, 0.42)), Vector((cx0, cy0, 0.36)), 52.0, "s_arch_floating"),
]
row_b = [
    # Same camera-facing rear view after smooth 22cm vertical drop -> 4U cases planted 0.0mm on floor!
    _render_tile(ks_lo, Vector((cx0 - 0.18, cy0 - 1.95, 0.42)), Vector((cx0, cy0, 0.36)), 52.0, "s_arch_dropped"),
    _render_tile(ks_um, Vector((cxm - 1.55, cym + 1.55, 1.00)), Vector((cx0, cy0 - 0.15, 0.34)), 46.0, "s_unveil_3q"),
    _render_tile(ks_lo, Vector((cx0 + 0.16, cy0 - 1.32, 0.44)), Vector((cx0 - 0.31, cy0, 0.28)), 48.0, "s_mech_closeup"),
]
_save_grid([row_a, row_b], proxy_dir / "agv_anymachine_6view.jpg")
print(f"AGV_6VIEW_OK -> {proxy_dir / 'agv_anymachine_6view.jpg'}", flush=True)
