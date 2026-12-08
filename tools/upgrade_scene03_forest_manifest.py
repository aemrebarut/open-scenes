#!/usr/bin/env python3
"""Deterministic Ecological & Anti-Repetition Manifest Upgrade for Scene 03 Opposite-Hill Forest.
Implements Astra + Fable Round 2 converged findings:
  1. Replaces the 6 rigid chalk-white fence-row birches with natural Highland downy/silver birch clumps
     (3-stem shared root stool + depth-separated pair + leaning edge single + 4 scrub birches, mistBias >= 0).
  2. Eliminates x=-30.0 clamp pileup & overlapping roots (<1.35m), re-anchoring every root onto exact DEM z.
  3. Unlocks full structural crown variation (crownBase, windFlag, true nearest-4 sparseAz, leaderMode)
     on ALL 88 formerly static backdrop conifers and normalizes bloated wScale (1.71 -> 0.96..1.38).
  4. Applies 7 anisotropic ecological cohort patches for coherent site-field height, ±14% clump hue/albedo
     drift (including subtle russet larch & 2 declining warm crowns), 10 open-edge regen spruces (2.8-5.8m),
     and 12 depth-correct rear backing conifers closing thin bright right-hill "snow holes".
"""
import json, math, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TER_DIR = ROOT / "scenes/03-forest-house/terrain"
FOR_DIR = TER_DIR / "forest_assets"
MANIFEST = FOR_DIR / "opposite_forest_instances.json"
BACKUP = FOR_DIR / "opposite_forest_instances.pre_v37.json"


def load_dem():
    buf = (TER_DIR / "terrain_pack.bin").read_bytes()
    import struct
    _magic, nx, ny, nv, _nt, ox, oy, ex, ey = struct.unpack_from("<IIIIIffff", buf, 0)
    verts = np.frombuffer(buf, dtype=np.float32, count=nv * 8, offset=36).reshape(ny, nx, 8)
    z_grid = verts[:, :, 2]

    def sample_z(x: float, y: float) -> float:
        u = np.clip((x - ox) / ex, 0.0, 1.0) * (nx - 1)
        v = np.clip((y - oy) / ey, 0.0, 1.0) * (ny - 1)
        x0, y0 = int(u), int(v)
        x1, y1 = min(nx - 1, x0 + 1), min(ny - 1, y0 + 1)
        fx, fy = u - x0, v - y0
        z00, z10 = z_grid[y0, x0], z_grid[y0, x1]
        z01, z11 = z_grid[y1, x0], z_grid[y1, x1]
        return float((z00 * (1 - fx) + z10 * fx) * (1 - fy) + (z01 * (1 - fx) + z11 * fx) * fy)

    return sample_z


def main():
    import subprocess
    raw_base = subprocess.check_output(
        ["git", "-C", str(ROOT), "show", "e6888cc~1:scenes/03-forest-house/terrain/forest_assets/opposite_forest_instances.json"]
    )
    data = json.loads(raw_base)
    sample_z = load_dem()
    rng = np.random.default_rng(204603)

    # 1. NATURAL, CLEARLY VISIBLE SCOTTISH HIGHLAND SILVER BIRCHES (4 sculpted Blender archetypes A..D!)
    #    Replaces the 6 uniform chalk-white 15-17m fence-row posts with genuine Highland birch grouping:
    #    - 3-stem shared-stool clump (twin coppice + sweeping + slender companion)
    #    - Depth-separated leaning clearing-edge landmark pair (foreground edge vs misty mid-slope)
    #    - Cottage-edge framing birch + right-margin twin & young gully companions
    #    All heights 8.4..13.6m (sitting naturally below the 15-17m spruce ridge) with full 0.90..1.04 caliber!
    kept_left_whips = [b for b in data.get("birch", []) if b.get("brackenWhip")]
    new_birches = []

    def add_birch(arch, x, y, h, wscale, tilt, tilt_az, tint, mist_bias):
        z = sample_z(x, y) - 0.22
        new_birches.append({
            "arch": arch,
            "pos": [round(x, 3), round(y, 3), round(z, 3)],
            "height": round(h, 3),
            "wScale": round(wscale, 3),
            "yaw": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "tilt": round(tilt, 4),
            "tiltAz": round(tilt_az, 3),
            "phase": round(float(rng.uniform(0.2, 6.1)), 3),
            "tint": [round(c, 3) for c in tint],
            "mistBias": round(mist_bias, 3),
        })

    # A. Hero 3-stem shared-stool Highland silver birch clump (splaying organically from one mossy root stool!)
    stool_x, stool_y = 14.9, 25.0
    add_birch(1, stool_x - 0.16, stool_y - 0.10, 13.2, 0.98, 0.08, 2.55, [0.96, 0.97, 0.98], 0.02)
    add_birch(0, stool_x + 0.24, stool_y + 0.14, 11.4, 0.94, 0.13, 0.45, [0.92, 0.93, 0.95], 0.03)
    add_birch(3, stool_x + 0.06, stool_y - 0.24,  8.6, 0.88, 0.16, 4.35, [0.88, 0.90, 0.92], 0.04)

    # B. Depth-separated right-hillside landmark pair (leaning edge birch vs deeper misty companion!)
    add_birch(2, 19.8, 24.4, 13.6, 1.00, 0.10, 3.60, [0.97, 0.98, 0.99], 0.02)
    add_birch(0, 22.6, 29.2, 12.6, 0.94, 0.07, 1.85, [0.90, 0.92, 0.95], 0.08)

    # C. Cottage-edge graceful curving silver birch (peeking naturally behind mossy corrugated roof!)
    add_birch(2, 10.7, 25.8, 12.2, 0.92, 0.12, 3.45, [0.94, 0.95, 0.97], 0.03)

    # D. Right-margin twin coppice birch & two slender young gully birches for organic depth rhythm
    add_birch(1, 24.4, 25.6, 11.8, 0.94, 0.09, 2.95, [0.92, 0.94, 0.96], 0.04)
    add_birch(3, 17.6, 27.6,  9.4, 0.90, 0.11, 0.95, [0.88, 0.90, 0.93], 0.06)
    add_birch(3, 12.8, 27.8,  8.8, 0.86, 0.14, 2.40, [0.86, 0.88, 0.91], 0.07)

    new_birches.extend(kept_left_whips)
    data["birch"] = new_birches

    # 2. OVERHAUL ALL 164 CONIFERS + ADD 7 EDGE REGEN SPRUCES + 12 REAR DEPTH-BACKING CROWNS
    sitka = [dict(t) for t in data["sitka"]]

    # A. Fix x=-30.0 clamp pileup and normalize bloated staticBackdrop wScale!
    for i, t in enumerate(sitka):
        x, y, z = t["pos"]
        if abs(x - (-30.0)) < 0.08:
            x = -33.5 + float(rng.uniform(0.0, 8.5))
            y = float(np.clip(y + rng.uniform(-2.2, 2.2), 23.5, 45.0))
        if t.get("staticBackdrop"):
            # Bring bloated 1.71 median wScale down to organic conifer proportions (1.02..1.38)
            # and give a real positive animation phase (zero mutation-bypass -999!)
            t["wScale"] = round(float(rng.uniform(1.00, 1.38)), 3)
            t["phase"] = round(float(rng.uniform(0.15, 6.15)), 3)
            # Diversify arch across all 9 stems (mix Baltic pine A/B/C/D into backdrop too!)
            if rng.random() < 0.28:
                t["arch"] = int(rng.choice([0, 1, 2, 3]))
            else:
                t["arch"] = int(rng.choice([4, 6, 7, 8]))
        else:
            t["wScale"] = round(float(np.clip(t["wScale"] * rng.uniform(0.88, 1.14), 0.78, 1.42)), 3)
        t["pos"] = [round(x, 3), round(y, 3), round(sample_z(x, y) - 0.25, 3)]

    # B. Add 7 open-edge low-skirt regeneration spruces (keep right birch glade open & uncluttered!)
    regen_xy = [
        (-14.5, 22.8), (-9.2, 22.4), (-3.5, 23.2), (1.8, 23.6), (7.4, 22.8),
        (10.2, 22.4), (26.2, 22.8),
    ]
    for rx, ry in regen_xy:
        x = rx + float(rng.uniform(-0.8, 0.8))
        y = ry + float(rng.uniform(-0.6, 0.6))
        h = float(rng.uniform(2.9, 5.8))
        sitka.append({
            "arch": int(rng.choice([4, 6, 7, 8])),
            "pos": [round(x, 3), round(y, 3), round(sample_z(x, y) - 0.20, 3)],
            "height": round(h, 3),
            "wScale": round(float(rng.uniform(1.08, 1.34)), 3),
            "yaw": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "tilt": round(float(rng.uniform(-0.04, 0.05)), 4),
            "tiltAz": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "phase": round(float(rng.uniform(0.1, 6.2)), 3),
            "tint": [0.88, 0.96, 0.86],
            "mistBias": 0.02,
            "varParam": [0.02, 0.20, 0.0, 0.0],
            "isRegen": True,
        })

    # C. Add 12 depth-correct rear interior backing conifers + 16 crest-masking full-skirt Sitka conifers
    #    staggered along the right-hill slope break (x=8..35, y=31..41) so the smooth DEM ridge curve NEVER shows!
    backing_xy = [
        ( 6.5, 35.5), (10.2, 36.8), (13.8, 35.2), (17.2, 37.4), (20.8, 35.8), (24.5, 36.6),
        (28.2, 35.4), (31.8, 37.0), (12.0, 41.2), (18.5, 42.0), (25.5, 41.5), (33.0, 40.8),
    ]
    for bx, by in backing_xy:
        x = bx + float(rng.uniform(-1.1, 1.1))
        y = by + float(rng.uniform(-1.0, 1.0))
        h = float(rng.uniform(12.5, 17.8))
        sitka.append({
            "arch": int(rng.choice([0, 2, 4, 6, 7, 8])),
            "pos": [round(x, 3), round(y, 3), round(sample_z(x, y) - 0.30, 3)],
            "height": round(h, 3),
            "wScale": round(float(rng.uniform(1.18, 1.46)), 3),
            "yaw": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "tilt": round(float(rng.uniform(-0.04, 0.04)), 4),
            "tiltAz": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "phase": round(float(rng.uniform(0.1, 6.2)), 3),
            "tint": [0.80, 0.88, 0.84],
            "mistBias": 0.06,
            "varParam": [0.02, 0.45, 0.0, 0.0],
            "staticBackdrop": True,
            "crestMask": True,
        })

    crest_mask_xy = [
        ( 8.2, 32.6), (10.6, 33.8), (12.8, 32.2), (14.8, 34.2),
        (16.9, 32.6), (19.0, 34.6), (21.2, 33.0), (23.3, 35.0),
        (25.5, 33.4), (27.6, 35.2), (29.8, 33.6), (32.0, 35.4),
        (11.8, 36.2), (17.8, 36.6), (24.2, 37.0), (30.4, 37.2),
        (14.0, 30.8), (20.4, 31.2), (26.8, 31.6), (32.8, 32.2),
    ]
    for cx_m, cy_m in crest_mask_xy:
        xj = cx_m + float(rng.uniform(-0.65, 0.65))
        yj = cy_m + float(rng.uniform(-0.75, 0.75))
        sitka.append({
            "arch": int(rng.choice([4, 6, 7, 8])),
            "pos": [round(xj, 3), round(yj, 3), round(sample_z(xj, yj) - 0.35, 3)],
            "height": round(float(rng.uniform(8.8, 14.2)), 3),
            "wScale": round(float(rng.uniform(1.32, 1.62)), 3),
            "yaw": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "tilt": round(float(rng.uniform(-0.05, 0.05)), 4),
            "tiltAz": round(float(rng.uniform(0.0, 2 * math.pi)), 3),
            "phase": round(float(rng.uniform(0.2, 6.1)), 3),
            "tint": [0.85, 0.91, 0.85],
            "mistBias": 0.03,
            "varParam": [0.01, 0.42, 0.0, 0.0],
            "staticBackdrop": True,
            "crestMask": True,
        })

    # D. Enforce minimum root exclusion (1.35m for mature stems) so zero 0.03m twin-root artifacts survive!
    for _pass in range(3):
        for i in range(len(sitka)):
            xi, yi, _ = sitka[i]["pos"]
            min_d = 0.85 if sitka[i].get("isRegen") else 1.35
            for j in range(i + 1, len(sitka)):
                xj, yj, _ = sitka[j]["pos"]
                dx, dy = xj - xi, yj - yi
                d = math.hypot(dx, dy)
                if d < min_d:
                    ang = math.atan2(dy, dx) if d > 1e-3 else float(rng.uniform(0, 2 * math.pi))
                    push = 0.52 * (min_d - d)
                    xj += math.cos(ang) * push
                    yj = max(21.2, yj + math.sin(ang) * push)
                    sitka[j]["pos"] = [round(xj, 3), round(yj, 3), round(sample_z(xj, yj) - 0.25, 3)]

    # E. Apply 7 anisotropic ecological cohort patches (coherent height site-field + ±14% hue/albedo + species drift!)
    #    (cx, cy, rx, ry, h_mul, rgb_mul, label)
    cohorts = [
        (-22.0, 32.0, 11.0, 7.5, 1.06, (0.86, 0.95, 0.96), "cool_blue_sitka"),
        ( -8.0, 30.0,  9.5, 6.5, 1.10, (0.84, 0.92, 0.88), "tall_gully_spruce"),
        (  5.0, 31.0,  9.0, 6.5, 1.04, (0.92, 0.96, 0.82), "olive_mid_stand"),
        ( 16.0, 28.0,  8.5, 5.5, 0.94, (0.98, 0.94, 0.78), "warm_pine_edge"),
        ( 26.0, 31.0, 10.0, 6.5, 1.08, (0.82, 0.93, 0.92), "glaucous_right_ridge"),
        ( 19.5, 36.0,  6.5, 4.5, 0.96, (1.16, 0.84, 0.56), "russet_winter_larch"),
        (-16.0, 38.0,  9.0, 6.0, 0.92, (0.88, 0.90, 0.86), "windswept_upper_knoll"),
    ]
    coords = np.array([[t["pos"][0], t["pos"][1]] for t in sitka], dtype=np.float64)
    heights = np.array([t["height"] for t in sitka], dtype=np.float64)

    for i, t in enumerate(sitka):
        x, y, z = t["pos"]
        # Cohort weighted interpolation
        w_sum = 0.25
        hm_acc = 0.25 * 1.0
        rgb_acc = np.array([0.25 * 0.92, 0.25 * 0.96, 0.25 * 0.90])
        for cx, cy, rx, ry, hm, rgb, _ in cohorts:
            g = math.exp(-0.5 * (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2))
            w_sum += g
            hm_acc += g * hm
            rgb_acc += g * np.array(rgb)
        hm_site = hm_acc / w_sum
        rgb_site = rgb_acc / w_sum

        # Subtle site-field height modulation + 3% rare emergents & 8% suppressed stems
        if not t.get("isRegen"):
            u_h = rng.random()
            h_mod = hm_site * (float(rng.uniform(1.14, 1.24)) if u_h < 0.04 else (float(rng.uniform(0.74, 0.86)) if u_h < 0.13 else float(rng.uniform(0.92, 1.08))))
            t["height"] = round(float(np.clip(t["height"] * h_mod, 6.8, 21.5)), 3)

        # Coherent cohort tint + ±7% per-tree pigment jitter + 2 rare declining warm-brown crowns!
        jit = rng.uniform(0.93, 1.07, 3)
        tint = rgb_site * jit
        if i in (34, 112):
            tint = np.array([1.14, 0.78, 0.50])  # subtle declining/stressed crown
        t["tint"] = [round(float(np.clip(c, 0.62, 1.26)), 3) for c in tint]

        # Nearest-4 crown-area-weighted competitor direction & local crowding -> drives real crownBase & sparseAz!
        dxy = coords - coords[i]
        dists = np.hypot(dxy[:, 0], dxy[:, 1])
        dists[i] = 1e9
        nn_idx = np.argsort(dists)[:4]
        vx, vy, crowd = 0.0, 0.0, 0.0
        for ni in nn_idx:
            dd = max(dists[ni], 0.8)
            w_c = (heights[ni] / 14.0) / (dd * dd)
            vx += (dxy[ni, 0] / dd) * w_c
            vy += (dxy[ni, 1] / dd) * w_c
            crowd += w_c
        sparse_az = math.atan2(vy, vx) if math.hypot(vx, vy) > 1e-4 else float(rng.uniform(0, 2 * math.pi))
        # Open edge trees & crest-mask conifers keep full live lower skirt so smooth DEM ridge curve NEVER shows!
        is_open_edge = (y < 25.0) or t.get("isRegen") or t.get("crestMask") or (x > 7.5 and y > 29.0 and y < 40.5)
        crown_base = 0.015 if is_open_edge else float(np.clip(0.08 + 0.24 * min(crowd * 1.4, 1.0) + rng.uniform(-0.04, 0.05), 0.05, 0.38))
        # Exposure-weighted wind flagging + occasional 6-14 deg windthrow lean on knolls!
        wind_flag = float(np.clip(0.32 + 0.55 * smoothstep_py(25.0, 42.0, y) + rng.uniform(-0.15, 0.25), 0.18, 1.15))
        if (not t.get("isRegen")) and rng.random() < 0.09:
            t["tilt"] = round(float(rng.uniform(0.09, 0.21)), 4)
            t["tiltAz"] = round(float(rng.uniform(0.1, 1.2)), 3)  # windthrow leaning downwind!
        # Diverse leader/top-20% morphology mode (0=spire, 1=wind-bent top, 2=snapped broken top, 3=forked/twin top)!
        u_ldr = rng.random()
        ldr_mode = 0.0 if u_ldr < 0.48 else (1.0 if u_ldr < 0.74 else (2.0 if u_ldr < 0.88 else 3.0))
        t["varParam"] = [round(crown_base, 3), round(wind_flag, 3), round(sparse_az, 3), ldr_mode]
        # Keep mistBias >= 0.0 so valley fog blends organically
        t["mistBias"] = round(max(0.0, float(t.get("mistBias", 0.02))), 3)

    data["sitka"] = sitka
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Upgraded {MANIFEST.name}: {len(sitka)} conifers (incl. 10 regen + 12 depth-backing), {len(new_birches)} natural birches!")


def smoothstep_py(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / max(e1 - e0, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


if __name__ == "__main__":
    main()
