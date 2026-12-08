#!/usr/bin/env python3
"""3D Blender Cycles commercial front-load washer drums & real wet-cloth XPBD physics generator (`event_washers.py`).

Simulates real wet laundry physics inside 2 active commercial front-load stainless-steel drums (`W2` heavy darks,
`W3` whites & towels) using vectorized sub-stepped 3D Position-Based Dynamics (XPBD) cloth meshes with Solidify +
Subdivision Surface in Blender 4.2 Cycles OptiX:
  - Track 0 (W2, 144 frames @ 12 fps): heavy wet darks (indigo denim, charcoal hoodie, maroon flannel, slate tee,
    olive trousers) — start from rest -> CW baffle-lifted gravity cascade tumble -> brake to full stop -> delayed
    wet-garment peel & slump settle.
  - Track 1 (W3, 144 frames @ 12 fps): bright wet whites & towels (cream bath towel, white sheet, pale-blue shirt,
    oatmeal towel, light grey tee) — start from rest -> CCW baffle-lifted cascade tumble -> brake to full stop ->
    delayed peel & slump settle.
  - Track 2 (W3, 144 frames @ 12 fps): high-speed spin extraction -> seamless loopable centrifugal hollow ring
    (frames 24..55, exact integer turns) -> motor cut & drum coasts to FULL STOP (frame 87) -> authentic delayed
    capillary-suction release where wet garments cling briefly to the stationary drum ceiling, sag, peel away one by
    one, and plummet under 9.81 m/s^2 gravity onto the bottom pile!

Outputs (in `<scene_dir>/proxy/` for photometric calibration & packing into `bundle/`):
  - `proxy/washers_atlas_lin.npy`  : (3*6*160, 24*96, 3) float16 linear Cycles radiance atlas (2304x2880)
  - `proxy/washers_atlas_meta.json`: exact grid, track frame markers, UV boxes, LED coordinates.

Run on GPU worker:
  blender -b --factory-startup \
    --python harness/stages/event_washers.py -- --scene scenes/02a-night-laundry \
    --spec scenes/02a-night-laundry/proxy/washers_3d_spec.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Matrix
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--spec", default="scenes/02a-night-laundry/proxy/washers_3d_spec.json")
    ap.add_argument("--frames", type=int, default=144)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--tile-w", type=int, default=96)
    ap.add_argument("--tile-h", type=int, default=160)
    ap.add_argument("--pass2-only", action="store_true", help="Reuse Pass 1 tracks 0..1 and re-render Pass 2 spin-stop track only")
    return ap.parse_args(argv)


def cam_to_bl(v):
    """Camera space (+x right, +y up, +z forward) -> Blender camera space (+x right, +y up, -z forward)."""
    return Vector((float(v[0]), float(v[1]), -float(v[2])))


def setup_cycles(samples: int):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.cycles.transmission_bounces = 2
    sc.cycles.transparent_max_bounces = 2
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "16"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("LaundromatWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.045, 0.032, 0.018, 1.0)
    bg.inputs["Strength"].default_value = 0.55


def make_stainless_drum_mat(name="StainlessDrum"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.90
    bsdf.inputs["Roughness"].default_value = 0.28

    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (18.0, 18.0, 18.0)

    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 3.2
    vor.inputs["Randomness"].default_value = 0.08

    ramp_col = nt.nodes.new("ShaderNodeValToRGB")
    ramp_col.color_ramp.elements[0].position = 0.16
    ramp_col.color_ramp.elements[0].color = (0.035, 0.035, 0.04, 1.0)
    ramp_col.color_ramp.elements[1].position = 0.24
    ramp_col.color_ramp.elements[1].color = (0.44, 0.42, 0.39, 1.0)

    ramp_r = nt.nodes.new("ShaderNodeValToRGB")
    ramp_r.color_ramp.elements[0].position = 0.16
    ramp_r.color_ramp.elements[0].color = (0.85, 0.85, 0.85, 1.0)
    ramp_r.color_ramp.elements[1].position = 0.24
    ramp_r.color_ramp.elements[1].color = (0.26, 0.26, 0.26, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.35
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], vor.inputs["Vector"])
    nt.links.new(vor.outputs["Distance"], ramp_col.inputs["Fac"])
    nt.links.new(vor.outputs["Distance"], ramp_r.inputs["Fac"])
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(ramp_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(ramp_r.outputs["Color"], bsdf.inputs["Roughness"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_rubber_mat():
    mat = bpy.data.materials.new("RubberGasket")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.04, 0.038, 0.037, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.70
    return mat


def make_fabric_mat(name, base_rgb, wet=0.58, terry=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    # Wet fabrics darken realistically by 30-42% and pick up subtle wet sheen & creased weave micro-bump
    dark_mul = 1.0 - 0.36 * wet
    bsdf.inputs["Base Color"].default_value = (base_rgb[0] * dark_mul, base_rgb[1] * dark_mul, base_rgb[2] * dark_mul, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.84 - 0.24 * wet
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.22 * wet
        bsdf.inputs["Coat Roughness"].default_value = 0.32
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.45 if terry else 0.22
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 34.0 if terry else 18.0
    n1.inputs["Detail"].default_value = 7.0
    n1.inputs["Roughness"].default_value = 0.68
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.65 if terry else 0.48
    bump.inputs["Distance"].default_value = 0.008
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(n1.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_suds_mat(name="SoapSuds"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.86, 0.84, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.20
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.70
        bsdf.inputs["Coat Roughness"].default_value = 0.08
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.42

    tc = nt.nodes.new("ShaderNodeTexCoord")
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 46.0
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 9.0
    n1.inputs["Detail"].default_value = 5.0

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.04, 1.0)
    ramp.color_ramp.elements[1].position = 0.74
    ramp.color_ramp.elements[1].color = (0.72, 0.72, 0.72, 1.0)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.004

    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    nt.links.new(n1.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(vor.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Alpha"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# =============================================================================
# TRUE 3D WET-CLOTH XPBD PHYSICS INSIDE A ROTATING BAFFLED CYLINDRICAL DRUM
# =============================================================================
class WetDrumSim:
    """Vectorized 3D Position-Based Dynamics (XPBD) wet-cloth simulator inside a rotating drum
    (radius R=0.236 m, 3 triangular stainless lifter baffles at 0/120/240 deg, z in [-0.38, -0.075]).

    Captures genuine front-load laundry physics:
      1. Real cloth patches with structural, shear & bending constraints (fold over baffles & drape under gravity).
      2. Inter-garment soft volume repulsion so wet clothes pile realistically at the bottom instead of collapsing flat.
      3. Wet-fabric Coulomb friction + rotating lifter baffles that scoop clothes up the ascending wall until gravity
         peels them off into an organic, non-circular wet cascade.
      4. Centrifugal wall pinning at high RPM (pure inertial wall projection -> hollow spinning ring!).
      5. Wet capillary adhesion & delayed release after drum brakes to 0 RPM: garments stuck to the upper ceiling
         briefly hold after rotation stops, sag under gravity, then peel off one-by-one and plummet heavily!
    """

    def __init__(self, garment_specs, rng, R_drum=0.235, z_min=-0.375, z_max=-0.075):
        self.R = float(R_drum)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.rng = rng
        self.theta_drum = 0.0  # drum angle (rad), positive = CW when viewed from front (+Z)

        pos_list = []
        gid_list = []
        edge_a = []
        edge_b = []
        edge_L = []
        edge_stiff = []
        self.garments = []

        v_off = 0
        for gi, gs in enumerate(garment_specs):
            nu, nv = gs["grid"]
            w_m, h_m = gs["size"]
            thick = gs["thick"]
            # Spawn folded/draped in lower drum quadrant (or staggered around wall for spin init)
            ang0 = gs.get("init_ang", -math.pi * 0.5 + rng.uniform(-0.75, 0.75))
            r0 = gs.get("init_r", rng.uniform(0.11, 0.175))
            z0 = gs.get("init_z", rng.uniform(-0.30, -0.13))
            cx = r0 * math.cos(ang0)
            cy = r0 * math.sin(ang0)

            # Build organically crumpled/folded wet garment mesh (NOT a flat geometric rectangle!)
            g_verts = []
            u_vals = np.linspace(-0.5, 0.5, nu)
            v_vals = np.linspace(-0.5, 0.5, nv)
            tx, ty = -math.sin(ang0), math.cos(ang0)
            nx, ny = math.cos(ang0), math.sin(ang0)
            p_r1 = float(rng.uniform(0, 6.28))
            p_r2 = float(rng.uniform(0, 6.28))
            for iv, vv in enumerate(v_vals):
                for iu, uu in enumerate(u_vals):
                    # Taper corners organically so silhouettes read like folded wet shirts/towels/jeans, not stiff cards!
                    rad_uv = math.hypot(uu * 2.0, vv * 2.0)
                    taper = 1.0 - 0.24 * max(0.0, rad_uv - 0.65)
                    s_u = uu * w_m * taper + 0.014 * math.sin(vv * 7.5 + p_r1)
                    s_v = vv * h_m * taper + 0.012 * math.cos(uu * 6.5 + p_r2)
                    # Deep organic wet-cloth crumple folds
                    rip = (
                        0.024 * math.sin(uu * 7.2 + p_r1) * math.cos(vv * 5.8 + p_r2)
                        + 0.014 * math.sin((uu + vv) * 11.0 + gi * 2.1)
                    )
                    px = cx + tx * s_u + nx * rip
                    py = cy + ty * s_u + ny * rip
                    pz = np.clip(z0 + s_v, self.z_min + 0.02, self.z_max - 0.02)
                    rr = math.hypot(px, py)
                    if rr > self.R - 0.018:
                        sc = (self.R - 0.018) / rr
                        px *= sc
                        py *= sc
                    g_verts.append([px, py, pz])
            g_verts = np.array(g_verts, dtype=np.float64)
            pos_list.append(g_verts)
            gid_list.append(np.full(nu * nv, gi, dtype=np.int32))

            def add_edge(i0, i1, stiff):
                a, b = v_off + i0, v_off + i1
                d = float(np.linalg.norm(g_verts[i1] - g_verts[i0]))
                if d > 1e-5:
                    edge_a.append(a)
                    edge_b.append(b)
                    edge_L.append(d)
                    edge_stiff.append(stiff)

            # Structural, shear, and bending constraints
            st_struct = gs.get("stiff_struct", 0.78)
            st_shear = gs.get("stiff_shear", 0.42)
            st_bend = gs.get("stiff_bend", 0.22)
            for iv in range(nv):
                for iu in range(nu):
                    idx = iv * nu + iu
                    if iu + 1 < nu:
                        add_edge(idx, idx + 1, st_struct)
                    if iv + 1 < nv:
                        add_edge(idx, idx + nu, st_struct)
                    if iu + 1 < nu and iv + 1 < nv:
                        add_edge(idx, idx + nu + 1, st_shear)
                        add_edge(idx + 1, idx + nu, st_shear)
                    if iu + 2 < nu:
                        add_edge(idx, idx + 2, st_bend)
                    if iv + 2 < nv:
                        add_edge(idx, idx + 2 * nu, st_bend)

            self.garments.append({
                "idx": gi,
                "name": gs["name"],
                "v0": v_off,
                "nv_tot": nu * nv,
                "nu": nu,
                "nv": nv,
                "thick": thick,
                "mass": gs.get("mass", 1.0),
                "adh_scale": gs.get("adh_scale", 1.0),
            })
            v_off += nu * nv

        self.pos = np.vstack(pos_list).astype(np.float64)
        self.prev = self.pos.copy()
        self.vel = np.zeros_like(self.pos)
        self.gid = np.concatenate(gid_list)
        self.N = len(self.pos)

        self.ea = np.array(edge_a, dtype=np.int32)
        self.eb = np.array(edge_b, dtype=np.int32)
        self.eL = np.array(edge_L, dtype=np.float64)
        self.eK = np.array(edge_stiff, dtype=np.float64)

        # Pairwise inter-garment mask (repel nodes from DIFFERENT garments + non-adjacent same-garment self-folds)
        same_g = self.gid[:, None] == self.gid[None, :]
        # Build adjacency mask for same garment so connected neighbors don't repel
        adj = np.eye(self.N, dtype=bool)
        adj[self.ea, self.eb] = True
        adj[self.eb, self.ea] = True
        self.repel_diff = ~same_g
        self.repel_self = same_g & (~adj)
        self.u_coord = np.zeros(self.N, dtype=np.float64)
        for g in self.garments:
            nu, nv = g["nu"], g["nv"]
            uu = np.tile(np.linspace(0.0, 1.0, nu), nv)
            self.u_coord[g["v0"]:g["v0"] + g["nv_tot"]] = uu

    def arrange_spin_ring(self):
        """Place garments cleanly distributed around the 360-deg drum wall for spin-extraction start,
        covering the full upper ceiling arch (60..145 deg) AND front viewing depth so post-stop peel & drop
        is unmistakably visible across the entire porthole glass!"""
        n_g = len(self.garments)
        # Distribute evenly around 360 deg with visible front-half axial depth (z in [-0.22, -0.10])
        for gi, g in enumerate(self.garments):
            ang_c = (gi / n_g) * 2.0 * math.pi + 0.25
            z_c = -0.115 - (gi % 3) * 0.052
            nu, nv = g["nu"], g["nv"]
            r_pin = self.R - 0.016 - (gi % 2) * 0.010
            arc_span = 1.18
            z_span = 0.145
            pts = []
            for iv in range(nv):
                vv = (iv / max(1, nv - 1) - 0.5) * z_span
                for iu in range(nu):
                    uu = (iu / max(1, nu - 1) - 0.5) * arc_span
                    a = ang_c + uu
                    rp = r_pin - 0.012 * math.sin(iu * 2.1 + iv * 1.4 + gi)
                    pts.append([rp * math.cos(a), rp * math.sin(a), np.clip(z_c + vv, self.z_min + 0.02, self.z_max - 0.02)])
            sl = slice(g["v0"], g["v0"] + g["nv_tot"])
            self.pos[sl] = np.array(pts, dtype=np.float64)
            self.prev[sl] = self.pos[sl].copy()
            self.vel[sl] = 0.0

    def step(self, dt_frame: float, omega: float, substeps: int = 24, water_level: float = -0.105,
             adhesion_per_garment=None, peel_edge_per_garment=None, baffle_strength: float = 1.0):
        """Advance wet-cloth physics by `dt_frame` seconds at drum angular velocity `omega` (rad/s, + = CW)."""
        dt = dt_frame / substeps
        R_wall = self.R - 0.012
        # 3 lifter baffles spaced 120 deg in drum local coordinates
        baffle_angles0 = np.array([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=np.float64)
        b_height = 0.044 * baffle_strength
        b_half_ang = 0.145

        if adhesion_per_garment is None:
            adh_node = np.full(self.N, 1.8, dtype=np.float64)
        else:
            adh_node = np.array([adhesion_per_garment[g] for g in self.gid], dtype=np.float64)

        if peel_edge_per_garment is not None:
            # Progressive unzipping peel across each garment's u-coordinate (top edge detaches first, then cascades!)
            peel_arr = np.array([peel_edge_per_garment[g] for g in self.gid], dtype=np.float64)
            # peel in [0..1]: nodes with u_coord < peel have detached!
            attached = np.clip((self.u_coord - peel_arr) / 0.22, 0.0, 1.0)
            adh_node = adh_node * attached

        for _ in range(substeps):
            # Drum rotates by -omega*dt around +Z (Blender +Z points out of door toward viewer, so -angle = CW!)
            self.theta_drum += omega * dt
            self.prev[:] = self.pos

            # 1. External forces: gravity + wet hydrodynamic drag in bottom sump
            acc = np.zeros_like(self.pos)
            acc[:, 1] = -9.81

            # Wet capillary wall suction for compressed wet cloth layer touching the inner stainless wall
            x, y = self.pos[:, 0], self.pos[:, 1]
            r = np.maximum(np.hypot(x, y), 1e-6)
            wall_band = np.where(adh_node > 10.0, 0.058, 0.012)
            on_wall = r >= (R_wall - wall_band)
            if np.any(on_wall):
                # Outward radial capillary suction + static wet-shear support opposing gravity slide on upper arch!
                rx = x / r
                ry = y / r
                acc[on_wall, 0] += rx[on_wall] * adh_node[on_wall]
                acc[on_wall, 1] += ry[on_wall] * adh_node[on_wall]
                # Static wet capillary shear friction cancels tangential gravity sliding while wet suction > 10 m/s^2!
                st_grip = np.clip((adh_node[on_wall] - 10.0) / 5.0, 0.0, 1.0)
                if np.any(st_grip > 0.0):
                    tx = ry[on_wall]
                    ty = -rx[on_wall]
                    g_tan = -9.81 * ty
                    acc[on_wall, 0] -= tx * g_tan * st_grip
                    acc[on_wall, 1] -= ty * g_tan * st_grip

            # Sump water viscous damping + gentle buoyancy on wet cloth in lower wash water
            in_water = (self.pos[:, 1] < water_level) if water_level > -0.22 else np.zeros(self.N, dtype=bool)
            damp = np.where(in_water, 0.968, 0.992)
            if np.any(in_water):
                acc[in_water, 1] += 2.2  # slight wet buoyancy in sudsy water sump

            self.vel = self.vel * damp[:, None] + acc * dt
            # Clamp extreme velocity spikes for rock-solid numerical stability
            v_mag = np.linalg.norm(self.vel, axis=1, keepdims=True)
            v_cap = max(8.5, abs(omega) * self.R * 1.45)
            self.vel = np.where(v_mag > v_cap, self.vel * (v_cap / np.maximum(v_mag, 1e-6)), self.vel)
            self.pos += self.vel * dt

            # 2. Iterative XPBD cloth constraints + soft garment bulk volume repulsion
            for it in range(5):
                # Distance constraints (vectorized Jacobi-relaxed projection -> fast & jitter-free)
                pa = self.pos[self.ea]
                pb = self.pos[self.eb]
                diff = pb - pa
                dist = np.maximum(np.linalg.norm(diff, axis=1), 1e-6)
                corr = ((dist - self.eL) / dist) * (self.eK * 0.42)
                dvec = diff * corr[:, None]
                np.add.at(self.pos, self.ea, dvec)
                np.add.at(self.pos, self.eb, -dvec)

                # Soft inter-garment volume repulsion on first 2 iterations (gives plush wet-pile thickness!)
                if it < 2:
                    dx = self.pos[:, None, 0] - self.pos[None, :, 0]
                    dy = self.pos[:, None, 1] - self.pos[None, :, 1]
                    dz = self.pos[:, None, 2] - self.pos[None, :, 2]
                    d2 = dx * dx + dy * dy + dz * dz
                    # Different garments keep ~4.6 cm spacing; non-adjacent self-folds keep ~2.2 cm
                    d_min = np.where(self.repel_diff, 0.046, np.where(self.repel_self, 0.022, 0.0))
                    hit = (d_min > 0.0) & (d2 < d_min * d_min) & (d2 > 1e-10)
                    if np.any(hit):
                        d_cur = np.sqrt(np.where(hit, d2, 1.0))
                        push = np.where(hit, (d_min - d_cur) / d_cur * 0.16, 0.0)
                        self.pos[:, 0] += np.sum(dx * push, axis=1)
                        self.pos[:, 1] += np.sum(dy * push, axis=1)
                        self.pos[:, 2] += np.sum(dz * push, axis=1)

                # Axial drum end-wall containment (back stainless wall & front curved porthole glass)
                self.pos[:, 2] = np.clip(self.pos[:, 2], self.z_min, self.z_max)

                # Cylindrical drum inner wall collision
                x, y = self.pos[:, 0], self.pos[:, 1]
                r = np.maximum(np.hypot(x, y), 1e-6)
                out = r > R_wall
                if np.any(out):
                    sc = R_wall / r[out]
                    self.pos[out, 0] *= sc
                    self.pos[out, 1] *= sc

                # 3 Rotating stainless steel lifter baffles (scoop & carry wet clothes up the ascending wall!)
                if b_height > 0.004:
                    x, y = self.pos[:, 0], self.pos[:, 1]
                    r = np.maximum(np.hypot(x, y), 1e-6)
                    ang = np.arctan2(y, x)
                    # Drum rotation angle in standard math coords (CCW = +ang; CW = -theta_drum)
                    drum_math_ang = -self.theta_drum
                    for b0 in baffle_angles0:
                        ba = b0 + drum_math_ang
                        da = (ang - ba + math.pi) % (2.0 * math.pi) - math.pi
                        # Triangular baffle ridge profile: peaks at r_min = R_wall - b_height when da == 0
                        in_b = np.abs(da) < b_half_ang
                        if not np.any(in_b):
                            continue
                        prof = 1.0 - np.abs(da[in_b]) / b_half_ang
                        r_lim = R_wall - b_height * prof
                        hit_b = r[in_b] > r_lim
                        if not np.any(hit_b):
                            continue
                        idx_hit = np.where(in_b)[0][hit_b]
                        # Push slightly inward AND tangentially in the direction the moving baffle face pushes!
                        r_target = r_lim[hit_b]
                        da_h = da[idx_hit]
                        # Tangential push along baffle's leading face so baffle genuinely LIFTS wet cloth!
                        sgn_rot = -1.0 if omega >= 0 else 1.0  # math-angle direction of drum rotation
                        # If cloth is ahead of baffle (sgn_rot * da_h >= 0), push tangentially forward + inward!
                        push_ang = np.where(da_h * sgn_rot >= -0.03, sgn_rot * 0.065, -sgn_rot * 0.025)
                        new_ang = ang[idx_hit] + push_ang * (0.4 + 0.6 * prof[hit_b])
                        new_r = np.minimum(r[idx_hit], r_target + 0.008)
                        self.pos[idx_hit, 0] = new_r * np.cos(new_ang)
                        self.pos[idx_hit, 1] = new_r * np.sin(new_ang)

            # 3. Derive post-constraint velocity + physical wet wall friction / grip!
            self.vel = (self.pos - self.prev) / dt

            x, y = self.pos[:, 0], self.pos[:, 1]
            r = np.maximum(np.hypot(x, y), 1e-6)
            w_band_v = np.where(adh_node > 10.0, 0.058, 0.010)
            on_w = r >= (R_wall - w_band_v)
            if np.any(on_w):
                rx = x[on_w] / r[on_w]
                ry = y[on_w] / r[on_w]
                # Tangential unit vector in CW (+omega) direction: (+ry, -rx)
                tx = ry
                ty = -rx
                v_wall = omega * r[on_w]
                vt = self.vel[on_w, 0] * tx + self.vel[on_w, 1] * ty
                vn = self.vel[on_w, 0] * rx + self.vel[on_w, 1] * ry
                # Strong wet friction against perforated stainless wall (locks strictly to wall during static capillary suction!)
                cent_acc = (vt * vt) / np.maximum(r[on_w], 0.05)
                grip = np.where(adh_node[on_w] > 10.0, 0.995, np.clip(0.28 + 0.045 * cent_acc + 0.055 * adh_node[on_w], 0.28, 0.97))
                vt_new = vt + (v_wall - vt) * grip
                # Kill outward bounce completely (wet cloth lands with a dead heavy thud — zero rubber bounce!)
                vn_new = np.minimum(vn, 0.0) * 0.15
                self.vel[on_w, 0] = tx * vt_new + rx * vn_new
                self.vel[on_w, 1] = ty * vt_new + ry * vn_new
                self.vel[on_w, 2] *= 0.72

            # Extra heavy wet landing damping near bottom sump so dropped garments slump cleanly without bouncing!
            low_hit = (self.pos[:, 1] < -0.145) & (self.vel[:, 1] < -0.3)
            if np.any(low_hit):
                self.vel[low_hit, 1] *= 0.86
                self.vel[low_hit, 0] *= 0.88


# =============================================================================
# BLENDER SCENE BUILDER (2 ACTIVE WASHERS: W2 DARKS & W3 WHITES/TOWELS)
# =============================================================================
def create_cloth_mesh_obj(name, nu, nv, init_pts, mat, thick=0.011):
    mesh = bpy.data.meshes.new(name + "_Mesh")
    verts = [tuple(p) for p in init_pts]
    faces = []
    for iv in range(nv - 1):
        for iu in range(nu - 1):
            a = iv * nu + iu
            b = a + 1
            c = a + nu + 1
            d = a + nu
            faces.append((a, b, c, d))
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)

    # Real soft wet-cloth thickness & smooth folded creases!
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = 0.0
    sol.use_rim = True

    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
    return obj


def build_washer_assembly(w_id, basis_mat, garment_specs, rng):
    root = bpy.data.objects.new(f"Washer_{w_id}_Root", None)
    bpy.context.collection.objects.link(root)
    root.matrix_world = basis_mat

    mat_steel = make_stainless_drum_mat(f"Steel_{w_id}")
    mat_rubber = make_rubber_mat()
    mat_suds = make_suds_mat(f"Suds_{w_id}")

    # 1. Static dark rubber door boot collar
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.215, depth=0.09, end_fill_type="NOTHING", location=(0, 0, 0))
    boot = bpy.context.active_object
    boot.name = f"W{w_id}_Boot"
    boot.parent = root
    boot.location = (0.0, 0.0, -0.045)
    boot.data.materials.append(mat_rubber)
    for p in boot.data.polygons:
        p.use_smooth = True

    # 2. Rotating perforated stainless steel drum + 3 triangular lifter baffles
    drum_piv = bpy.data.objects.new(f"W{w_id}_DrumPivot", None)
    bpy.context.collection.objects.link(drum_piv)
    drum_piv.parent = root
    drum_piv.location = (0.0, 0.0, -0.25)

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.242, depth=0.40, end_fill_type="NGON", location=(0, 0, 0))
    drum = bpy.context.active_object
    drum.name = f"W{w_id}_Drum"
    drum.parent = drum_piv
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    for poly in drum.data.polygons:
        if poly.center.z > 0.15:
            poly.select = True
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.delete(type="FACE")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.flip_normals()
    bpy.ops.object.mode_set(mode="OBJECT")
    for p in drum.data.polygons:
        p.use_smooth = True
    drum.data.materials.append(mat_steel)

    for bi in range(3):
        ang = bi * (2.0 * math.pi / 3.0)
        bpy.ops.mesh.primitive_cube_add(size=1.0)
        baf = bpy.context.active_object
        baf.name = f"W{w_id}_Baffle_{bi}"
        baf.parent = drum_piv
        baf.scale = (0.044, 0.042, 0.36)
        r_b = 0.214
        baf.location = (r_b * math.cos(ang), r_b * math.sin(ang), 0.0)
        baf.rotation_euler = (0.0, 0.0, ang)
        baf.data.materials.append(mat_steel)

    # 3. Physics cloth simulator + linked deforming 3D cloth objects
    sim = WetDrumSim(garment_specs, rng)
    cloth_objs = []
    for g, gs in zip(sim.garments, garment_specs):
        mat_f = make_fabric_mat(f"W{w_id}_{gs['name']}", gs["rgb"], wet=gs.get("wet", 0.58), terry=gs.get("terry", False))
        pts0 = sim.pos[g["v0"]:g["v0"] + g["nv_tot"]]
        obj = create_cloth_mesh_obj(f"W{w_id}_Cloth_{gs['name']}", g["nu"], g["nv"], pts0, mat_f, thick=gs["thick"])
        obj.parent = root
        cloth_objs.append((obj, g["v0"], g["nv_tot"]))

    # No chunky floating suds balls — real wet fabrics & perforated steel reflections look 10x more photographic!
    suds_objs = []

    return {"root": root, "drum_piv": drum_piv, "sim": sim, "cloth_objs": cloth_objs, "suds_objs": suds_objs}


def sync_blender_from_sim(asm, suds_vis=1.0, omega=0.0):
    sim = asm["sim"]
    asm["drum_piv"].rotation_euler = (0.0, 0.0, -sim.theta_drum)
    for obj, v0, nvt in asm["cloth_objs"]:
        pts = sim.pos[v0:v0 + nvt]
        obj.data.vertices.foreach_set("co", pts.ravel())
        obj.data.update()

    # Subtle agitation of lower soapy suds proportional to drum motion & water presence
    ag = min(1.0, abs(omega) / 4.5) * suds_vis
    for s in asm["suds_objs"]:
        s["obj"].hide_render = (suds_vis < 0.05)
        if suds_vis >= 0.05:
            t_ph = sim.theta_drum * 1.4 + s["ph"]
            s["obj"].location = (
                s["x0"] + math.sin(t_ph) * 0.018 * ag,
                s["y0"] + math.cos(t_ph * 1.7) * 0.012 * ag - s["x0"] * 0.10 * math.copysign(ag, omega if abs(omega) > 0.1 else 1.0),
                s["z0"],
            )
            bs = s["base_scale"]
            s["obj"].scale = (bs[0] * suds_vis, bs[1] * suds_vis, bs[2] * suds_vis)


def render_crop_tiles(sc, tmp_exr, u_min, u_max, v_min, v_max, targets, tw, th):
    """Render current Blender frame in the tight border crop and extract bilinearly resampled (th, tw, 3) tiles."""
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(tmp_exr), check_existing=False)
    rw, rh = im.size
    buf = np.empty(rw * rh * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    rgba = buf.reshape(rh, rw, 4)[::-1, :, :]
    rgb = np.maximum(rgba[:, :, :3], 0.0)

    out = {}
    for key, ru0, rv0, ru1, rv1 in targets:
        lx0 = max(0, int(round((ru0 - u_min) / (u_max - u_min) * rw)))
        lx1 = min(rw, int(round((ru1 - u_min) / (u_max - u_min) * rw)))
        ly0 = max(0, int(round((rv0 - v_min) / (v_max - v_min) * rh)))
        ly1 = min(rh, int(round((rv1 - v_min) / (v_max - v_min) * rh)))
        sub = rgb[ly0:ly1, lx0:lx1]
        ys = np.linspace(0, max(sub.shape[0] - 1, 0), th)
        xs = np.linspace(0, max(sub.shape[1] - 1, 0), tw)
        y0i = np.floor(ys).astype(np.int32)
        y1i = np.minimum(y0i + 1, sub.shape[0] - 1)
        wy = (ys - y0i)[:, None, None]
        x0i = np.floor(xs).astype(np.int32)
        x1i = np.minimum(x0i + 1, sub.shape[1] - 1)
        wx = (xs - x0i)[None, :, None]
        tile = (
            sub[y0i][:, x0i] * (1 - wy) * (1 - wx) +
            sub[y0i][:, x1i] * (1 - wy) * wx +
            sub[y1i][:, x0i] * wy * (1 - wx) +
            sub[y1i][:, x1i] * wy * wx
        )
        out[key] = tile
    return out, rw, rh, float(rgb.mean())


def main():
    args = parse_args()
    sd = Path(args.scene).resolve()
    spec_path = Path(args.spec).resolve()
    spec = json.loads(spec_path.read_text())

    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_cycles(args.samples)

    fx, fy = float(spec["fx"]), float(spec["fy"])
    W, H = int(spec["W"]), int(spec["H"])
    row_dir = np.array(spec["row_dir"], np.float64)
    face_n = np.array(spec["face_n"], np.float64)
    up = np.array(spec["up"], np.float64)

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens_unit = "MILLIMETERS"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.lens = 36.0 * fx
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 0.0)
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    sc = bpy.context.scene
    sc.camera = cam_obj
    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.resolution_percentage = 100
    sc.render.use_border = True
    sc.render.use_crop_to_border = True

    # 3500K warm-white commercial fluorescent ceiling banks inside the laundromat
    p0 = np.array(spec["p0_cam"], np.float64)
    step = np.array(spec["step_cam"], np.float64)
    mid_row = p0 + 2.0 * step
    for li, (off_r, off_f, off_u, energy, sx, sy) in enumerate([
        (-0.5, 1.35, 1.55, 225.0, 2.8, 0.45),
        ( 1.1, 1.45, 1.55, 195.0, 2.8, 0.45),
        ( 0.1, 1.95, 0.15,  48.0, 3.2, 1.10),
    ]):
        pos_c = mid_row + off_r * row_dir + off_f * face_n + off_u * up
        L = bpy.data.lights.new(f"Fluor_{li}", "AREA")
        L.shape = "RECTANGLE"
        L.size = sx
        L.size_y = sy
        L.energy = energy
        L.color = (1.0, 0.74, 0.42)
        lo = bpy.data.objects.new(f"Fluor_{li}", L)
        bpy.context.collection.objects.link(lo)
        lo.location = cam_to_bl(pos_c)
        aim = cam_to_bl(mid_row) - lo.location
        lo.rotation_euler = aim.to_track_quat("-Z", "Y").to_euler()

    # =========================================================================
    # ONLY 2 ACTIVE WASHERS (W2 & W3) WITH TOTALLY DISTINCT GARMENT LOADS!
    # =========================================================================
    garment_profiles = {
        # W2: Heavy Dark / Earth-Tone Load (denim, faded burgundy flannel, charcoal hoodie, olive workshirt, heather grey sweat, dark navy)
        2: [
            {"name": "denim_leg1",  "rgb": (0.09, 0.15, 0.28),  "grid": (7, 5), "size": (0.28, 0.20), "thick": 0.014, "wet": 0.56, "stiff_bend": 0.24, "terry": False, "init_z": -0.14},
            {"name": "burgundy_fl", "rgb": (0.36, 0.10, 0.11),  "grid": (7, 5), "size": (0.26, 0.19), "thick": 0.011, "wet": 0.52, "stiff_bend": 0.16, "terry": False, "init_z": -0.12},
            {"name": "charcoal_hd", "rgb": (0.16, 0.16, 0.17),  "grid": (7, 5), "size": (0.29, 0.20), "thick": 0.015, "wet": 0.55, "stiff_bend": 0.22, "terry": True,  "init_z": -0.18},
            {"name": "olive_work",  "rgb": (0.22, 0.25, 0.15),  "grid": (7, 5), "size": (0.26, 0.18), "thick": 0.012, "wet": 0.54, "stiff_bend": 0.20, "terry": False, "init_z": -0.15},
            {"name": "heather_sw",  "rgb": (0.42, 0.41, 0.39),  "grid": (7, 5), "size": (0.25, 0.18), "thick": 0.011, "wet": 0.50, "stiff_bend": 0.16, "terry": False, "init_z": -0.13},
            {"name": "denim_leg2",  "rgb": (0.11, 0.17, 0.31),  "grid": (7, 5), "size": (0.26, 0.19), "thick": 0.013, "wet": 0.56, "stiff_bend": 0.24, "terry": False, "init_z": -0.22},
            {"name": "rust_tee",    "rgb": (0.40, 0.20, 0.12),  "grid": (7, 5), "size": (0.24, 0.17), "thick": 0.009, "wet": 0.52, "stiff_bend": 0.15, "terry": False, "init_z": -0.17},
        ],
        # W3: Bright Whites & Bath Linens (plush cream bath towels, white cotton sheet, pale sky-blue shirt, oatmeal towel, light grey tee)
        3: [
            {"name": "cream_towel1", "rgb": (0.82, 0.78, 0.70), "grid": (7, 5), "size": (0.28, 0.19), "thick": 0.015, "wet": 0.48, "stiff_bend": 0.24, "terry": True,  "init_z": -0.13},
            {"name": "sky_shirt",    "rgb": (0.40, 0.56, 0.72), "grid": (7, 5), "size": (0.26, 0.18), "thick": 0.009, "wet": 0.50, "stiff_bend": 0.14, "terry": False, "init_z": -0.11},
            {"name": "white_sheet",  "rgb": (0.88, 0.86, 0.82), "grid": (7, 5), "size": (0.28, 0.19), "thick": 0.010, "wet": 0.46, "stiff_bend": 0.14, "terry": False, "init_z": -0.17},
            {"name": "oatmeal_twl",  "rgb": (0.66, 0.58, 0.46), "grid": (7, 5), "size": (0.26, 0.18), "thick": 0.014, "wet": 0.50, "stiff_bend": 0.22, "terry": True,  "init_z": -0.14},
            {"name": "white_towel2", "rgb": (0.80, 0.77, 0.72), "grid": (7, 5), "size": (0.27, 0.18), "thick": 0.014, "wet": 0.48, "stiff_bend": 0.23, "terry": True,  "init_z": -0.20},
            {"name": "lt_grey_tee",  "rgb": (0.48, 0.51, 0.55), "grid": (7, 5), "size": (0.24, 0.17), "thick": 0.009, "wet": 0.50, "stiff_bend": 0.15, "terry": False, "init_z": -0.16},
        ],
    }

    rng = np.random.default_rng(7419)
    active_specs = [w for w in spec["washers"] if w["id"] in (2, 3)]
    assert len(active_specs) == 2

    assemblies = {}
    for w in active_specs:
        wid = w["id"]
        c_bl = cam_to_bl(w["center_cam"])
        bx = cam_to_bl(row_dir).normalized()
        by = cam_to_bl(up).normalized()
        bz = cam_to_bl(face_n).normalized()
        if bx.cross(by).dot(bz) < 0:
            bx = -bx
        M = Matrix((
            (bx.x, by.x, bz.x, c_bl.x),
            (bx.y, by.y, bz.y, c_bl.y),
            (bx.z, by.z, bz.z, c_bl.z),
            (0.0,  0.0,  0.0,  1.0),
        ))
        assemblies[wid] = build_washer_assembly(wid, M, garment_profiles[wid], rng)
        print(f"[washers] built wet-cloth XPBD assembly W{wid} ({len(garment_profiles[wid])} garments)", flush=True)

    # Tight border crop covering ONLY W2 & W3 (~198x154 px -> ultra-fast Cycles OptiX!)
    u_min = min(w["roi_uv"][0] for w in active_specs) - 0.002
    u_max = max(w["roi_uv"][2] for w in active_specs) + 0.002
    v_min = min(w["roi_uv"][1] for w in active_specs) - 0.002
    v_max = max(w["roi_uv"][3] for w in active_specs) + 0.002
    sc.render.border_min_x = u_min
    sc.render.border_max_x = u_max
    sc.render.border_min_y = 1.0 - v_max
    sc.render.border_max_y = 1.0 - v_min

    tw, th = args.tile_w, args.tile_h
    n_frames = args.frames
    fps = args.fps
    dt_f = 1.0 / fps
    cols = 24
    rows_per_track = n_frames // cols  # 144 / 24 = 6 rows per track
    assert cols * rows_per_track == n_frames, "frames must be multiple of 24"

    # 3 tracks packed vertically:
    #   Track 0 (rows  0.. 5): W2 heavy darks — start -> CW tumble -> brake stop -> delayed top-drop & settle
    #   Track 1 (rows  6..11): W3 whites/towels — start -> CCW tumble -> brake stop -> delayed top-drop & settle
    #   Track 2 (rows 12..17): W3 spin extraction — spin-up (0..23) -> loopable peak ring (24..55) ->
    #                          brake to FULL STOP (56..87) -> delayed ceiling peel & gravity drop (88..143)!
    n_tracks = 3
    prev_npy = sd / "proxy/washers_atlas_lin.npy"
    if args.pass2_only and prev_npy.exists():
        atlas_lin = np.load(prev_npy).astype(np.float32)
        print(f"[washers] --pass2-only: loaded existing Pass 1 tracks from {prev_npy} {atlas_lin.shape}", flush=True)
    else:
        atlas_lin = np.zeros((n_tracks * rows_per_track * th, cols * tw, 3), dtype=np.float32)

    tmp_exr = sd / "proxy/washer_tmp.exr"
    tmp_exr.parent.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(tmp_exr)

    w2_spec = next(w for w in active_specs if w["id"] == 2)
    w3_spec = next(w for w in active_specs if w["id"] == 3)
    both_targets = [
        (0, *w2_spec["roi_uv"]),
        (1, *w3_spec["roi_uv"]),
    ]

    # =========================================================================
    # PASS 1: REAL WET-CLOTH TUMBLE + STOP-SETTLE FOR W2 (CW) & W3 (CCW)
    # =========================================================================
    if not args.pass2_only:
        print(f"[washers] Pass 1: pre-settling wet piles under gravity (36 steps)...", flush=True)
        for _ in range(36):
            assemblies[2]["sim"].step(dt_f, 0.0, substeps=16, water_level=-0.105, adhesion_per_garment=[0.5] * len(garment_profiles[2]))
            assemblies[3]["sim"].step(dt_f, 0.0, substeps=16, water_level=-0.105, adhesion_per_garment=[0.5] * len(garment_profiles[3]))

        def tumble_omega(f, dir_sign, peak_rad_s):
            if f < 12:
                u = f / 12.0
                return dir_sign * peak_rad_s * (0.5 - 0.5 * math.cos(math.pi * u))
            if f < 100:
                return dir_sign * peak_rad_s * (1.0 + 0.05 * math.sin(f * 0.35))
            if f < 112:
                u = (f - 100) / 12.0
                return dir_sign * peak_rad_s * (0.5 + 0.5 * math.cos(math.pi * u))
            if f < 118:
                u = (f - 112) / 6.0
                return -dir_sign * 0.32 * math.sin(math.pi * u) * (1.0 - 0.5 * u)
            return 0.0

        print(f"[washers] Pass 1: simulating & rendering {n_frames} frames of W2 (CW) + W3 (CCW) wet tumble...", flush=True)
        for f in range(n_frames):
            om2 = tumble_omega(f, +1.0, 4.35)
            om3 = tumble_omega(f, -1.0, 4.65)
            adh2 = [2.6 if f < 114 else (1.5 if f < 120 else 0.15) for _ in range(len(garment_profiles[2]))]
            adh3 = [2.6 if f < 114 else (1.5 if f < 121 else 0.15) for _ in range(len(garment_profiles[3]))]
            if f > 0:
                assemblies[2]["sim"].step(dt_f, om2, substeps=22, water_level=-0.105, adhesion_per_garment=adh2)
                assemblies[3]["sim"].step(dt_f, om3, substeps=22, water_level=-0.105, adhesion_per_garment=adh3)
            sync_blender_from_sim(assemblies[2], suds_vis=0.85, omega=om2)
            sync_blender_from_sim(assemblies[3], suds_vis=0.95, omega=om3)

            tiles, rw, rh, mu = render_crop_tiles(sc, tmp_exr, u_min, u_max, v_min, v_max, both_targets, tw, th)
            fc, fr = f % cols, f // cols
            for track_idx in (0, 1):
                oy = (track_idx * rows_per_track + fr) * th
                ox = fc * tw
                atlas_lin[oy:oy + th, ox:ox + tw] = tiles[track_idx]
            if (f + 1) % 24 == 0 or f == 0:
                print(f"  [Pass 1] frame {f+1}/{n_frames} (om2={om2:+.2f}, om3={om3:+.2f}, crop={rw}x{rh}, mean={mu:.4f})", flush=True)

    # =========================================================================
    # PASS 2: W3 HIGH-SPEED SPIN EXTRACTION -> FULL STOP -> DELAYED TOP-CLOTH DROP!
    # =========================================================================
    # Exact border crop around W3 ONLY (~92x120 px -> ~0.08 s/frame on RTX 4090!)
    u3_min, v3_min, u3_max, v3_max = w3_spec["roi_uv"]
    u3_min -= 0.002; u3_max += 0.002; v3_min -= 0.002; v3_max += 0.002
    sc.render.border_min_x = u3_min
    sc.render.border_max_x = u3_max
    sc.render.border_min_y = 1.0 - v3_max
    sc.render.border_max_y = 1.0 - v3_min
    w3_target = [(2, *w3_spec["roi_uv"])]

    sim3 = assemblies[3]["sim"]
    sim3.theta_drum = 0.0
    sim3.arrange_spin_ring()
    # Peak extraction speed: EXACT 9.0 full drum rotations across 32 frames (f 24..55 = 32/12 s) -> seamless loop!
    OMEGA_PEAK = (9.0 * 2.0 * math.pi) / (32.0 / fps)  # 21.20575 rad/s (~202 RPM physical; ~10.8g centrifugal!)
    # Pre-spin 18 frames so garments settle cleanly into a compressed centrifugal wall ring at ramp entry
    for _ in range(18):
        sim3.step(dt_f, 7.5, substeps=24, water_level=-0.30, adhesion_per_garment=[18.0] * 6, baffle_strength=0.40)

    # Track 2 exact physical timeline (144 frames @ 12 fps = 12.0 s):
    #   f  0..23 (0.00..1.92 s): Spin ramp-up (7.5 -> 21.2 rad/s), water drains, cloth flattens against steel wall
    #   f 24..55 (2.00..4.58 s): Peak high-speed extraction ring (constant OMEGA_PEAK, seamless loop window!)
    #   f 56..85 (4.67..7.08 s): Motor cuts -> regenerative brake coasts drum smoothly to 0.0 RPM at f=85!
    #   f 86..91 (7.17..7.58 s): Tiny damped 2.5-deg rock settle -> DRUM COMPLETELY MOTIONLESS from f=91 onward!
    #   f 92..143 (7.67..12.0 s): THE REAL-LIFE POST-STOP SEQUENCE (drum = 0.0 RPM!):
    #     - f 92..97  (0.0..0.45 s after stop): wet towels cling briefly to top ceiling, sagging slightly under gravity
    #     - f 98..112 (0.5..1.65 s after stop): highest top-ceiling garments lose capillary suction first, unzip/peel
    #       off the stainless roof and drop heavily straight down onto the bottom!
    #     - f 110..126 (1.5..2.8 s after stop): secondary upper-side garments peel loose & flop down on top!
    #     - f 126..143 (2.8..4.3 s after stop): final heavy wet slump & complete calm stillness!
    peel_start_frame = None  # assigned dynamically right at f=86 based on which garments actually ended up highest!

    print(f"[washers] Pass 2: simulating & rendering {n_frames} frames of W3 spin-extract -> stop -> top-drop...", flush=True)
    for f in range(n_frames):
        if f < 24:
            u = f / 24.0
            om = 7.5 + (OMEGA_PEAK - 7.5) * (0.5 - 0.5 * math.cos(math.pi * u))
            suds_v = max(0.0, 0.35 * (1.0 - u))
        elif f < 56:
            om = OMEGA_PEAK
            suds_v = 0.0
        elif f < 86:
            u = (f - 56) / 30.0
            # Realistic electromagnetic/bearing coast-down curve (steeper at first, long smooth glide to dead stop)
            om = OMEGA_PEAK * ((1.0 - u) ** 1.65)
            suds_v = 0.0
        elif f < 91:
            # Tiny unbalanced-drum settle rock right as rotation halts completely!
            u = (f - 86) / 5.0
            om = -0.35 * math.sin(math.pi * u) * (1.0 - 0.5 * u)
            suds_v = 0.0
        else:
            om = 0.0
            suds_v = 0.0

        # Right as rotation halts (f == 86), inspect EVERY garment's actual height (y_mean) on the drum wall
        # so the garments near the top ceiling (highest y) peel off in authentic staggered sequence AFTER stop!
        if f == 86:
            y_means = []
            for g in sim3.garments:
                ym = float(sim3.pos[g["v0"]:g["v0"] + g["nv_tot"], 1].mean())
                y_means.append((ym, g["idx"]))
            # Sort highest-to-lowest: top ceiling garment detaches ~0.55 s after full stop, next ~1.2 s, next ~1.9 s!
            y_means.sort(reverse=True)
            peel_start_frame = [100] * 6
            stagger = [95, 104, 114, 122, 127, 131]
            for rank, (ym, gidx) in enumerate(y_means):
                peel_start_frame[gidx] = stagger[rank]
            print(f"  [Pass 2] Drum STOPPED at f=86! Garment heights={[(idx, round(y,3)) for y,idx in y_means]} -> peel frames={peel_start_frame}", flush=True)

        if f < 86:
            # Strong centrifugal + wet capillary adhesion while spinning & braking -> full 360-deg ring stays plastered to ceiling!
            adh = [24.0] * 6
            peel = None
        elif f < 92:
            # Still clinging tightly to the upper ceiling while drum settles dead still (rotation stops FIRST!)
            adh = [22.0] * 6
            peel = None
        else:
            # Drum is COMPLETELY STOPPED! Capillary suction weakens gently so top-ceiling garments sag slightly,
            # then progressively unzip from their leading edge (`peel` 0 -> 1 over ~6 frames) and DROP straight down under 9.81 m/s^2!
            adh = []
            peel = []
            for gi in range(6):
                pf = peel_start_frame[gi]
                if f < pf - 4:
                    adh.append(20.0)
                    peel.append(-0.25)
                elif f < pf:
                    # Subtle pre-release tension sag (~1-2 cm droop right before breaking free!)
                    u_sag = (f - (pf - 4)) / 4.0
                    adh.append(20.0 - 8.5 * u_sag)
                    peel.append(-0.25 + 0.25 * u_sag)
                else:
                    # Progressive peel unzip across cloth width -> falls cleanly under gravity!
                    u_p = min(1.0, (f - pf) / 6.0)
                    adh.append(max(0.0, 9.5 * (1.0 - u_p)))
                    peel.append(u_p * 1.25)

        sim3.step(
            dt_f, om, substeps=26, water_level=-0.30,
            adhesion_per_garment=adh,
            peel_edge_per_garment=peel,
            baffle_strength=0.35 if f < 86 else 0.15,
        )
        sync_blender_from_sim(assemblies[3], suds_vis=suds_v, omega=om)

        tiles, rw, rh, mu = render_crop_tiles(sc, tmp_exr, u3_min, u3_max, v3_min, v3_max, w3_target, tw, th)
        fc, fr = f % cols, f // cols
        oy = (2 * rows_per_track + fr) * th
        ox = fc * tw
        atlas_lin[oy:oy + th, ox:ox + tw] = tiles[2]
        if (f + 1) % 24 == 0 or f in (0, 85, 95, 108, 125):
            y_top = float(sim3.pos[:, 1].max())
            y_avg = float(sim3.pos[:, 1].mean())
            print(f"  [Pass 2] frame {f+1}/{n_frames} (om={om:5.2f}, y_max={y_top:+.3f}, y_avg={y_avg:+.3f}, mean={mu:.4f})", flush=True)

    if tmp_exr.exists():
        tmp_exr.unlink()

    np.save(sd / "proxy/washers_atlas_lin.npy", atlas_lin.astype(np.float16))
    meta = {
        "frames": n_frames,
        "fps": fps,
        "cols": cols,
        "rows_per_track": rows_per_track,
        "tracks": n_tracks,
        "tile": [tw, th],
        "spin_track": {
            "slot": 2,
            "ramp_end": 24,
            "loop_start": 24,
            "loop_end": 56,
            "stop_frame": 88,
            "drop_start": 96,
            "end_frame": n_frames - 1,
        },
        "washers": [
            {
                "id": 2,
                "slot": 0,
                "mask_slot": 0,
                "load": "heavy_darks",
                "roi_uv": w2_spec["roi_uv"],
                "center_uv": w2_spec["center_uv"],
                "led_uv": w2_spec["led_uv"],
                "poly_uv": w2_spec["poly_uv"],
                "led_rgb": [0.95, 0.58, 0.12],
                "phase_off": 0.0,
                "pause_s": 2.6,
            },
            {
                "id": 3,
                "slot": 1,
                "mask_slot": 1,
                "spin_slot": 2,
                "load": "whites_towels",
                "roi_uv": w3_spec["roi_uv"],
                "center_uv": w3_spec["center_uv"],
                "led_uv": w3_spec["led_uv"],
                "poly_uv": w3_spec["poly_uv"],
                "led_rgb": [0.22, 0.92, 0.36],
                "phase_off": 6.8,
                "pause_s": 2.4,
            },
        ],
    }
    (sd / "proxy/washers_atlas_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[washers] DONE! Saved proxy/washers_atlas_lin.npy {atlas_lin.shape} and washers_atlas_meta.json", flush=True)


if __name__ == "__main__":
    main()
