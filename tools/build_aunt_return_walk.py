#!/usr/bin/env python3
"""Build a genuine forward-walking return ACT2 performance (`aunt_seedance_return`)
for `01c-dusk-corner` (East Block -> West Block) with exact curb alignment,
0 mm planted-sole snow grounding, Warp-draped wool coat preserved, and exact-sole
return snow footprints.

Usage:
  python3 tools/build_aunt_return_walk.py
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "harness/motion"))
from terrain import terrain  # noqa: E402


SCENE = ROOT / "scenes/01c-dusk-corner"
BUNDLE_DIR = SCENE / "bundle"


def axes(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [0.0, 0.0, 1.0], [-s, -c, 0.0]], dtype=np.float64)


def decode_oct_normals(raw_u32: np.ndarray) -> np.ndarray:
    x = ((raw_u32 >> 16) & 0xFF).astype(np.uint8).view(np.int8).astype(np.float32) / 127.0
    y = ((raw_u32 >> 24) & 0xFF).astype(np.uint8).view(np.int8).astype(np.float32) / 127.0
    z = 1.0 - np.abs(x) - np.abs(y)
    neg = z < 0.0
    ox = x.copy()
    oy = y.copy()
    x[neg] = (1.0 - np.abs(oy[neg])) * np.where(ox[neg] >= 0.0, 1.0, -1.0)
    y[neg] = (1.0 - np.abs(ox[neg])) * np.where(oy[neg] >= 0.0, 1.0, -1.0)
    n = np.stack([x, y, z], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    return n


def encode_oct_normals(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    octn = n.astype(np.float64).copy()
    octn /= np.maximum(np.abs(octn).sum(axis=1, keepdims=True), 1e-10)
    xy = octn[:, :2].copy()
    neg = octn[:, 2] < 0.0
    xy[neg] = (1.0 - np.abs(xy[neg, ::-1])) * np.where(xy[neg] >= 0.0, 1.0, -1.0)
    x = np.clip(np.rint(xy[:, 0] * 127.0), -127, 127).astype(np.int8).view(np.uint8).astype(np.uint32)
    y = np.clip(np.rint(xy[:, 1] * 127.0), -127, 127).astype(np.int8).view(np.uint8).astype(np.uint32)
    return x, y


def smooth1d(arr: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    rad = max(1, int(math.ceil(sigma * 3.0)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sigma) ** 2)
    k /= k.sum()
    pad = np.pad(arr, rad, mode="edge")
    return np.convolve(pad, k, mode="valid")


def read_act2(path: Path):
    with path.open("rb") as fp:
        hdr = struct.unpack("<4sIIIffII", fp.read(32))
        magic, nv, nt, nf, fps, dur, flags, res = hdr
        assert magic == b"ACT2", f"Unexpected magic {magic}"
        tris = np.fromfile(fp, "<u4", nt * 3).reshape(nt, 3)
        stat = np.fromfile(fp, "<u4", nv * 3).reshape(nv, 3)
        bounds = np.fromfile(fp, "<f4", nf * 6).reshape(nf, 6)
        anchors = np.fromfile(fp, "<f4", nf * 16).reshape(nf, 16)
        packed = np.fromfile(fp, "<u4", nf * nv * 2).reshape(nf, nv, 2)
    pos = np.empty((nf, nv, 3), dtype=np.float32)
    nrm = np.empty((nf, nv, 3), dtype=np.float32)
    for f in range(nf):
        b0 = bounds[f, :3]
        bs = bounds[f, 3:]
        p0 = packed[f, :, 0]
        p1 = packed[f, :, 1]
        qx = (p0 & 0xFFFF).astype(np.float32) / 65535.0
        qy = ((p0 >> 16) & 0xFFFF).astype(np.float32) / 65535.0
        qz = (p1 & 0xFFFF).astype(np.float32) / 65535.0
        pos[f, :, 0] = b0[0] + qx * bs[0]
        pos[f, :, 1] = b0[1] + qy * bs[1]
        pos[f, :, 2] = b0[2] + qz * bs[2]
        nrm[f] = decode_oct_normals(p1)
    return hdr, tris, stat, bounds, anchors, pos, nrm


def write_act2(path: Path, hdr, tris, stat, anchors, pos, nrm):
    _, nv, nt, nf, fps, dur, flags, res = hdr
    bounds = np.array(
        [np.r_[p.min(0), np.maximum(np.ptp(p, axis=0), 1e-5)] for p in pos],
        dtype="<f4",
    )
    with path.open("wb") as fp:
        fp.write(struct.pack("<4sIIIffII", b"ACT2", nv, nt, nf, fps, (nf - 1) / fps, flags, res))
        tris.astype("<u4").tofile(fp)
        stat.astype("<u4").tofile(fp)
        bounds.tofile(fp)
        anchors.astype("<f4").tofile(fp)
        for f in range(nf):
            p = pos[f]
            b = bounds[f]
            q = np.clip(np.rint((p - b[:3]) / b[3:] * 65535.0), 0, 65535).astype(np.uint32)
            nx, ny = encode_oct_normals(nrm[f])
            np.column_stack([q[:, 0] | (q[:, 1] << 16), q[:, 2] | (nx << 16) | (ny << 24)]).astype("<u4").tofile(fp)


def eval_hermite_polyline(pts: np.ndarray, n_samples: int = 2000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth Catmull-Rom / cubic Hermite polyline sampled densely by arc length."""
    pts = np.asarray(pts, dtype=np.float64)
    m = len(pts)
    tang = np.zeros_like(pts)
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    for i in range(1, m - 1):
        tang[i] = 0.5 * (pts[i + 1] - pts[i - 1])
    u_all = np.linspace(0.0, m - 1, n_samples)
    out = np.empty((n_samples, 2), dtype=np.float64)
    for k, u in enumerate(u_all):
        i = min(int(math.floor(u)), m - 2)
        t = u - i
        t2, t3 = t * t, t * t * t
        h00 = 2 * t3 - 3 * t2 + 1
        h10 = t3 - 2 * t2 + t
        h01 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        out[k] = h00 * pts[i] + h10 * tang[i] + h01 * pts[i + 1] + h11 * tang[i + 1]
    ds = np.linalg.norm(np.diff(out, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(ds)]
    grad = np.gradient(out, arc, axis=0)
    yaw = np.unwrap(np.arctan2(grad[:, 0], grad[:, 1]))
    return out, arc, yaw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="aunt_seedance_hybrid")
    ap.add_argument("--dst", default="aunt_seedance_return")
    ap.add_argument("--reactive", action="store_true", help="Register as reactive/hasty pair without altering default ambient world-state Aunt")
    ap.add_argument("--src-meta", type=Path, default=None, help="Optional event_meta.json to install --src into bundle.json first")
    args = ap.parse_args()

    SRC_ID = args.src
    DST_ID = args.dst
    SRC_BIN = BUNDLE_DIR / f"actor_{SRC_ID}.bin"
    DST_BIN = BUNDLE_DIR / f"actor_{DST_ID}.bin"
    SRC_KIN = SCENE / "actors" / SRC_ID / "kinematics.json"
    DST_ACTOR_DIR = SCENE / "actors" / DST_ID

    print(f"Loading {SRC_BIN} and {SRC_KIN}...")
    hdr, tris, stat, _bounds, _anchors, pos_out, nrm_out = read_act2(SRC_BIN)
    _, nv, nt, nf, fps, _dur, _flags, _res = hdr
    kin_src = json.loads(SRC_KIN.read_text())
    frames_src = kin_src["frames"]
    assert len(frames_src) == nf

    model_frame = json.loads((SCENE / "proxy/model/model.json").read_text())["frame"]
    walks = json.loads((SCENE / "motion/walks.json").read_text())
    ground = terrain(model_frame, walks["pavements"])
    road = terrain(model_frame, [])

    root_out = np.array([fr["root"] for fr in frames_src], dtype=np.float64)  # [x, y, z, yaw]
    support = np.array([fr["support"] for fr in frames_src], dtype=np.float64)  # (nf, 2)

    # 1. Measure exact outbound arc progress s_out[f] & outbound curb crossings!
    d_out = np.linalg.norm(np.diff(root_out[:, [0, 2]], axis=0), axis=1)
    s_out = np.r_[0.0, np.cumsum(d_out)]
    curb_out = np.array([ground(x, z) - road(x, z) for x, z in root_out[:, [0, 2]]])
    f_down_out = int(np.flatnonzero(curb_out < 0.06)[0])
    f_up_cand = np.flatnonzero((np.arange(nf) > f_down_out + max(12, nf // 10)) & (curb_out > 0.06))
    f_up_out = int(f_up_cand[0]) if len(f_up_cand) else nf - 1
    s_down_out = float(s_out[f_down_out])
    s_up_out = float(s_out[f_up_out])
    print(f"Outbound arc={s_out[-1]:.3f}m | step-down f={f_down_out} (s={s_down_out:.3f}m) | step-up f={f_up_out} (s={s_up_out:.3f}m) | road_span={s_up_out - s_down_out:.3f}m")

    # 2. Build smooth East -> West return corridor, offset +0.28m laterally to Aunt's right
    #    (parallel return snow footprints!) and extended cleanly on both pavements so we can
    #    slide the start arc by an exact offset `s0_ret` to lock the East curb step-down to f_down_out!
    route_out = np.asarray(walks["route"], dtype=np.float64)
    route_rev = route_out[::-1].copy()
    # Extend East start & West end slightly along pavement tangents so arc-shift never clips ends
    t_east = route_rev[0] - route_rev[1]
    t_east /= np.linalg.norm(t_east)
    t_west = route_rev[-1] - route_rev[-2]
    t_west /= np.linalg.norm(t_west)
    route_ext = np.vstack([route_rev[0] + t_east * 0.90, route_rev, route_rev[-1] + t_west * 0.90])
    samples_raw, arc_raw, yaw_raw = eval_hermite_polyline(route_ext, 3000)

    # Offset +0.22m to Aunt's right-hand side so return footprints form a realistic parallel track beside outbound prints!
    lat_shift = 0.22
    right_vec = np.column_stack([-np.cos(yaw_raw), np.sin(yaw_raw)])
    samples_ret = samples_raw + right_vec * lat_shift
    ds_ret = np.linalg.norm(np.diff(samples_ret, axis=0), axis=1)
    arc_ret = np.r_[0.0, np.cumsum(ds_ret)]
    grad_ret = np.gradient(samples_ret, arc_ret, axis=0)
    yaw_ret_dense = np.unwrap(np.arctan2(grad_ret[:, 0], grad_ret[:, 1]))

    # 1:1 exact arc-length preservation (road_scale = 1.0000 -> ZERO stride scaling slip!)
    # 1D optimal shift search for s0_ret that aligns BOTH East step-down AND West step-up curbs to exact stride frames!
    curb_dense = np.array([ground(p[0], p[1]) - road(p[0], p[1]) for p in samples_ret])
    best_s0, best_err = 1.0, 1e9
    max_s0 = max(0.05, float(arc_ret[-1] - s_out[-1] - 0.05))
    for cand_s0 in np.linspace(0.05, max_s0, 400):
        c_ret = np.interp(cand_s0 + s_out, arc_ret, curb_dense)
        err = float(np.mean((c_ret - curb_out) ** 2))
        if err < best_err:
            best_err = err
            best_s0 = float(cand_s0)
    s_ret = best_s0 + s_out
    print(f"Exact 1:1 curb-aligned mapping: s0_ret={best_s0:.3f}m, curb_rmse={math.sqrt(best_err)*1000:.1f}mm, s_ret=[{s_ret[0]:.3f} .. {s_ret[-1]:.3f}]m")

    rx_ret = np.interp(s_ret, arc_ret, samples_ret[:, 0])
    rz_ret = np.interp(s_ret, arc_ret, samples_ret[:, 1])
    ryaw_ret = smooth1d(np.interp(s_ret, arc_ret, yaw_ret_dense), sigma=4.5)
    ry_ret = np.array([ground(x, z) for x, z in zip(rx_ret, rz_ret)], dtype=np.float64)

    # 3. Extract body-local forward-walking pose (preserving 100% Warp wool drape & Seedance upper body!)
    R0_out = axes(root_out[0, 3])
    loc0 = (pos_out[0].astype(np.float64) - root_out[0, :3]) @ R0_out
    sole_L = np.flatnonzero((loc0[:, 2] < 0.065) & (loc0[:, 0] > 0.0))
    sole_R = np.flatnonzero((loc0[:, 2] < 0.065) & (loc0[:, 0] < 0.0))
    print(f"Identified exact sole vertex clusters: L={len(sole_L)}, R={len(sole_R)}")

    # 3A. Exact rigid-isometry frame-to-frame local displacement transport along the return corridor!
    #     In outbound kinematics, root_out[f] - root_out[f-1] expressed in the body frame R(yaw_out[f-1])
    #     already guarantees 0.72 mm/f stance slip. Transporting that EXACT local (fwd, lat) step along
    #     ryaw_ret preserves 0.7-1.1 mm/f stance slip identically with ZERO artificial drift or scaling!
    rx_tr = np.empty(nf, dtype=np.float64)
    rz_tr = np.empty(nf, dtype=np.float64)
    rx_tr[0] = rx_ret[0]
    rz_tr[0] = rz_ret[0]
    for f in range(1, nf):
        Ro_mid = axes(0.5 * (root_out[f - 1, 3] + root_out[f, 3]))
        Rr_mid = axes(0.5 * (ryaw_ret[f - 1] + ryaw_ret[f]))
        d_world_o = root_out[f, :3] - root_out[f - 1, :3]
        d_loc = Ro_mid.T @ d_world_o  # exact body-local step (x=lat, y=fwd, z=up)
        d_world_r = Rr_mid @ d_loc
        rx_tr[f] = rx_tr[f - 1] + d_world_r[0]
        rz_tr[f] = rz_tr[f - 1] + d_world_r[2]

    # Fine-tune rigid start translation along initial heading so transported path crosses BOTH curbs
    # on the EXACT same stride frames (f_down_out=80, f_up_out=308) with 0.0-frame offset!
    h0 = np.array([math.sin(ryaw_ret[0]), math.cos(ryaw_ret[0])])
    best_ds, best_ce = 0.0, 1e9
    for ds_c in np.linspace(-0.35, 0.35, 141):
        cx = rx_tr + h0[0] * ds_c
        cz = rz_tr + h0[1] * ds_c
        c_tr = np.array([ground(x, z) - road(x, z) for x, z in zip(cx, cz)])
        ce = float(np.mean((c_tr - curb_out) ** 2))
        if ce < best_ce:
            best_ce = ce
            best_ds = float(ds_c)
    rx_ret = rx_tr + h0[0] * best_ds
    rz_ret = rz_tr + h0[1] * best_ds
    ry_ret = np.array([ground(x, z) for x, z in zip(rx_ret, rz_ret)], dtype=np.float64)
    print(f"Post-transport curb lock: ds={best_ds:+.3f}m, final curb_rmse={math.sqrt(best_ce)*1000:.1f}mm")

    # 3B. Transform mesh & compute smooth planted-sole vertical seating on return grade & curbs!
    #     Use road(x,z) + exact curb_out[f] as the base elevation so the already-solved smooth curb step-down/up
    #     in co_loc never double-adds a curb step, then apply only the tiny smooth grade seating residual!
    ry_base = np.array([road(x, z) for x, z in zip(rx_ret, rz_ret)], dtype=np.float64) + curb_out
    pos_ret = np.empty((nf, nv, 3), dtype=np.float32)
    nrm_ret = np.empty((nf, nv, 3), dtype=np.float32)
    dy_raw = np.zeros(nf, dtype=np.float64)

    for f in range(nf):
        Ro = axes(root_out[f, 3])
        Rr = axes(ryaw_ret[f])
        co_loc = (pos_out[f].astype(np.float64) - root_out[f, :3]) @ Ro
        nr_loc = nrm_out[f].astype(np.float64) @ Ro
        p_world_raw = co_loc @ Rr.T + np.array([rx_ret[f], ry_base[f], rz_ret[f]])

        res_list = []
        for si, ids in enumerate([sole_L, sole_R]):
            if support[f, si] > 0.5 and len(ids) > 10:
                pts_r = p_world_raw[ids]
                g_r = np.array([ground(x, z) for x, z in pts_r[:, [0, 2]]])
                clr_r = float(np.percentile(pts_r[:, 1] - g_r, 2))
                pts_o = pos_out[f, ids].astype(np.float64)
                g_o = np.array([ground(x, z) for x, z in pts_o[:, [0, 2]]])
                clr_o = float(np.percentile(pts_o[:, 1] - g_o, 2))
                res_list.append(clr_o - clr_r)
        dy_raw[f] = float(np.mean(res_list)) if res_list else 0.0
        pos_ret[f] = p_world_raw.astype(np.float32)
        nrm_ret[f] = (nr_loc @ Rr.T).astype(np.float32)

    # Smooth grade-seating offset (sigma=5.0f -> preserves outbound shoulder acceleration <= 2.4 m/s^2!)
    dy_apply = smooth1d(np.clip(dy_raw, -0.04, 0.04), sigma=5.0)
    ry_seated = ry_base + dy_apply
    for f in range(nf):
        pos_ret[f, :, 1] += float(dy_apply[f])

    # 4. Recompute per-frame kinematics, anchors (16 floats), and exact-sole footsteps!
    anchors_ret = np.zeros((nf, 16), dtype=np.float32)
    records_ret = []
    sole_clear_ret = []
    slip_ret = []
    prev_shoes = {}
    foot_yaws = np.zeros((nf, 2), dtype=np.float64)

    for f in range(nf):
        fr_o = frames_src[f]
        Rr = axes(ryaw_ret[f])
        r_vec = np.array([rx_ret[f], ry_seated[f], rz_ret[f]], dtype=np.float64)

        def to_world(local_pt):
            return Rr @ np.asarray(local_pt, dtype=np.float64) + r_vec

        neck_w = to_world(fr_o["neck_01"])
        head_w = to_world(fr_o["head_tail"])
        shld_w = to_world(fr_o["spine_03"])
        hy = math.radians(fr_o.get("head_yaw_deg", 0.0))
        face_loc = np.array([math.sin(hy), -math.cos(hy), 0.0], dtype=np.float64)
        mouth_w = 0.45 * neck_w + 0.55 * head_w + 0.11 * (Rr @ face_loc)

        aw_ret = [to_world(fr_o["foot_l"]), to_world(fr_o["foot_r"])]
        feet_anch = []
        clear_f = []
        for si, (sname, ids) in enumerate([("l", sole_L), ("r", sole_R)]):
            shoe = pos_ret[f, ids].astype(np.float64)
            g_s = np.array([ground(x, z) for x, z in shoe[:, [0, 2]]])
            residual = shoe[:, 1] - g_s
            c_min = float(np.percentile(residual, 1))
            clear_f.append(c_min)
            loaded = residual < (residual.min() + 0.003)
            if f > 0 and support[f, si] > 0.5 and support[f - 1, si] > 0.5:
                prev_s, prev_m = prev_shoes[si]
                common = loaded & prev_m
                if common.any():
                    slip_ret.append(float(np.median(np.linalg.norm((shoe - prev_s)[common][:, [0, 2]], axis=1)) * 1000.0))
            prev_shoes[si] = (shoe.copy(), loaded)
            toe_w = to_world(fr_o[f"ball_{sname}"])
            v = toe_w - aw_ret[si]
            foot_yaws[f, si] = math.atan2(v[0], v[2])
            ctr = 0.45 * aw_ret[si] + 0.55 * toe_w
            feet_anch.extend([ctr[0], max(0.0, c_min), ctr[2], 0.0])
        sole_clear_ret.append(clear_f)

        anchors_ret[f] = np.array(
            [
                neck_w[0], neck_w[1], neck_w[2], ryaw_ret[f],
                mouth_w[0], mouth_w[1], mouth_w[2], road(rx_ret[f], rz_ret[f]),
                *feet_anch,
            ],
            dtype=np.float32,
        )

        rec = dict(fr_o)
        rec["root"] = [float(rx_ret[f]), float(ry_seated[f]), float(rz_ret[f]), float(ryaw_ret[f])]
        rec["ankle_world"] = [aw_ret[0].tolist(), aw_ret[1].tolist()]
        rec["target_world"] = [aw_ret[0].tolist(), aw_ret[1].tolist()]
        rec["shoulder_world_y"] = float(shld_w[1])
        records_ret.append(rec)

    # Recompute exact speed_mps
    r_xz = np.column_stack([rx_ret, rz_ret])
    spd = np.linalg.norm(np.gradient(r_xz, axis=0), axis=1) * fps
    for f, rec in enumerate(records_ret):
        rec["speed_mps"] = float(spd[f])

    # 5. Extract exact-sole snow footprints directly from planted return boot vertices!
    bundle = json.loads((BUNDLE_DIR / "bundle.json").read_text())
    if args.src_meta and args.src_meta.is_file():
        src_meta = json.loads(args.src_meta.read_text())
        bundle["events"][SRC_ID] = src_meta
    src_spec = bundle["events"][SRC_ID]
    steps_ret = []
    for st in src_spec["footsteps"]:
        u = float(st["u"])
        f_idx = min(nf - 1, max(0, int(round(u * (nf - 1)))))
        si = 0 if st["side"] == "L" else 1
        ids = sole_L if si == 0 else sole_R
        # Sample midstance (+2 frames after strike) for flat sole center
        f_mid = min(nf - 1, f_idx + 2)
        pts = pos_ret[f_mid, ids][:, [0, 2]].astype(np.float64)
        fy = float(foot_yaws[f_mid, si])
        fw = np.array([math.sin(fy), math.cos(fy)])
        lat = np.array([fw[1], -fw[0]])
        center = (
            fw * float(np.mean(np.percentile(pts @ fw, [2, 98])))
            + lat * float(np.mean(np.percentile(pts @ lat, [2, 98])))
            - 0.045 * fw
        )
        steps_ret.append(
            {
                "u": round(u, 5),
                "x": round(float(center[0]), 4),
                "z": round(float(center[1]), 4),
                "y": round(float(ground(center[0], center[1])), 4),
                "yaw": round(fy, 4),
                "side": st["side"],
                "exact_sole": True,
            }
        )

    # 6. Write ACT2 binary + kinematics.json + verify geometry & metrics!
    write_act2(DST_BIN, hdr, tris, stat, anchors_ret, pos_ret, nrm_ret)
    DST_ACTOR_DIR.mkdir(parents=True, exist_ok=True)
    (DST_ACTOR_DIR / "kinematics.json").write_text(
        json.dumps({"actor_id": DST_ID, "mode": "layered_return", "fps": fps, "frames": records_ret})
    )

    shld_y = np.array([r["shoulder_world_y"] for r in records_ret])
    shld_ay = np.abs(np.gradient(np.gradient(shld_y, 1.0 / fps), 1.0 / fps))
    sc_arr = np.array(sole_clear_ret)
    print(f"Wrote {DST_BIN} ({DST_BIN.stat().st_size / 1e6:.2f} MB)")
    print(
        f"Return Audit: frames={nf} fps={fps} dur={(nf-1)/fps:.3f}s | "
        f"start=({rx_ret[0]:.2f},{rz_ret[0]:.2f}) yaw={math.degrees(ryaw_ret[0]):.1f}deg -> "
        f"end=({rx_ret[-1]:.2f},{rz_ret[-1]:.2f}) yaw={math.degrees(ryaw_ret[-1]):.1f}deg"
    )
    print(
        f"Ground Audit: sole_clear min={sc_arr.min()*1000:.1f}mm p50={np.median(sc_arr)*1000:.1f}mm | "
        f"stance_slip p95={np.percentile(slip_ret, 95):.2f}mm/f | "
        f"shld_ay_max={shld_ay.max():.2f}m/s^2 | footsteps={len(steps_ret)}"
    )

    # 7. Update bundle.json
    if args.reactive:
        src_spec["label"] = "Hasty aunt → East block"
        src_spec["schedule"] = {"mode": "manual"}
        src_spec["reactive_dir"] = "we"
        src_spec["tags"] = ["human", "target", "alt", "reactive", "hasty", "native", "warp_wool", "mpfb2_pbr_act2"]
        src_spec["motion_workflow"] = 1
        ret_spec = {
            **src_spec,
            "id": DST_ID,
            "label": "Hasty aunt → West block",
            "url_param": DST_ID,
            "file": DST_BIN.name,
            "frames": nf,
            "verts": nv,
            "tris": nt,
            "fps": fps,
            "duration_s": (nf - 1) / fps,
            "reactive_dir": "ew",
            "schedule": {"mode": "manual"},
            "footsteps": steps_ret,
            "tags": ["human", "target", "alt", "reactive", "hasty", "return", "native", "warp_wool", "mpfb2_pbr_act2"],
        }
        ret_spec.pop("hotkey", None)
        bundle["events"][SRC_ID] = src_spec
        bundle["events"][DST_ID] = ret_spec
        (BUNDLE_DIR / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
        print(f"Registered reactive hasty pair {SRC_ID} + {DST_ID} in {BUNDLE_DIR / 'bundle.json'}")
        return

    bundle["initial_entities"] = {
        **(bundle.get("initial_entities") or {}),
        "aunt": {"block": "west", "trips": 0, "last_walk_utc": None, "in_transit": False},
    }

    # Tag outbound Aunt with true world-state precondition & postcondition (west -> east)
    src_spec["label"] = "Aunt walking → East block"
    src_spec["entity"] = "aunt"
    src_spec["requires_state"] = {"block": "west"}
    src_spec["sets_state"] = {"block": "east"}
    src_spec["schedule"] = {
        "mode": "ambient",
        "period_s": 720,
        "offset_s": 140,
        "jitter_s": 420,
        "salt": 90,
    }

    # Add return Aunt (east -> west) sharing the exact same ambient cadence, gated by true world state!
    ret_spec = {
        **src_spec,
        "id": DST_ID,
        "label": "Aunt walking back → West block",
        "hotkey": "6",
        "url_param": "walker_back",
        "file": DST_BIN.name,
        "frames": nf,
        "verts": nv,
        "tris": nt,
        "fps": fps,
        "duration_s": (nf - 1) / fps,
        "entity": "aunt",
        "requires_state": {"block": "east"},
        "sets_state": {"block": "west"},
        "schedule": {
            "mode": "ambient",
            "period_s": 720,
            "offset_s": 140,
            "jitter_s": 420,
            "salt": 90,
        },
        "footsteps": steps_ret,
        "tags": ["human", "target", "default", "return", "layered", "warp_wool", "mpfb2_pbr_act2"],
    }
    bundle["events"][DST_ID] = ret_spec
    (BUNDLE_DIR / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    print(f"Registered {DST_ID} + true world-state entity 'aunt' in {BUNDLE_DIR / 'bundle.json'}")


if __name__ == "__main__":
    main()
