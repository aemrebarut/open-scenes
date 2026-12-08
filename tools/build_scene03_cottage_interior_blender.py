#!/usr/bin/env python3
"""
Blender 4.x Architectural & Interior Builder for Scene 03 Highland Cottage (`build_scene03_cottage_interior_blender.py`).

Driven strictly by the sub-pixel calibrated `scenes/03-forest-house/terrain/cottage_architecture.json`:
Exports 4 watertight, vertex-AO-baked .hmesh assets (48B/vert: pos3, nrm3, uv2, vcol4):
  1. scenes/03-forest-house/terrain/hero_assets/scene03_house_massing.hmesh
     Full 3D watertight house volume (Main Stone Croft 4 walls + hidden rear walls + front/rear pitched roof +
     chimney stack + Lean-to Timber/Corrugated Workshop) with true physical cutouts for all 6 windows!
     Used for exact 3D shadows, full 3D orbit views, and future Jeep/Drone lighting bounces on ALL sides.
  2. scenes/03-forest-house/terrain/hero_assets/scene03_window_frames.hmesh
     Super-detailed 3D stone reveals, sloped drip sills, stepped 2-over-2 sash, door transom casing,
     creosoted timber workshop framing, all mullions, glazing bars & wrought-iron hardware for W1..W4.
  3. scenes/03-forest-house/terrain/hero_assets/scene03_interior.hmesh
     Exceptionally detailed 3D interior of BOTH rooms (Main Stone Croft + Timber Lean-to Workshop):
     lime-washed stone walls, exposed oak joists & rafters, flagstones, glowing peat hearth & iron stove,
     enamel porch pendant lamp right behind W2 transom, coat pegs & waxed oilskin jacket, W1 stoneware jug,
     kerosene lamp & pleated linen curtain, oak farmhouse table & spindle chairs, stocked croft dresser,
     L-shaped scarred timber workbench, cast-iron bench vise, ceramic mugs & varnish jars along W3R sill,
     storm lantern, coiled rope, galvanized watering can & bucket, terracotta pots, crates, back-wall tool
     pegboard with hand saw & chisels, and hanging workshop task lamp!
  4. scenes/03-forest-house/terrain/hero_assets/scene03_window_glass.hmesh
     Real 3D glass panes seated in every window rebate with per-pane [0..1] UVs for Schlick Fresnel
     reflection, crown-glass waviness & corner mist condensation.

Also saves `scenes/03-forest-house/terrain/hero_assets/cottage_lights.json` with exact 3D world positions
of the Porch Pendant Lamp (W2), Workshop Task Lamp (W3R/W4), and Peat Hearth Fire (W1) for live WebGPU lighting!

Run:
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python tools/build_scene03_cottage_interior_blender.py
"""
import json, math, os, struct
import bpy
import bmesh
from mathutils import Vector, Matrix
import numpy as np

ARCH_PATH = "scenes/03-forest-house/terrain/cottage_architecture.json"
OUT_DIR   = "scenes/03-forest-house/terrain/hero_assets"
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_basis(origin, ux, uy, uz):
    """4x4 world matrix from origin and column vectors (ux, uy, uz)."""
    M = Matrix.Identity(4)
    for r in range(3):
        M[r][0] = float(ux[r])
        M[r][1] = float(uy[r])
        M[r][2] = float(uz[r])
        M[r][3] = float(origin[r])
    return M


class MeshBuilder:
    """Clean, fast BMesh accumulator with explicit per-part material/AO/room vcol tagging."""
    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.uv_layer = self.bm.loops.layers.uv.new("UVMap")
        self.col_layer = self.bm.loops.layers.color.new("Col")

    def _tag_verts(self, verts, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5, uv_scale=1.0, box_uv=True):
        vset = {v for v in verts if v.is_valid}
        faces = set()
        for v in vset:
            for f in v.link_faces:
                if f.is_valid and all(fv in vset for fv in f.verts):
                    faces.add(f)
        for f in faces:
            f.normal_update()
            n = f.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            # True face-tangent orthogonal metric UV projection (eliminates stretching/shear on 64.2-deg angled walls!)
            if az >= 0.72:
                # Floor/ceiling/sloped roof: project along wall-horizontal tangent or world XY
                u_ax = Vector((1.0, 0.0, 0.0))
                v_ax = Vector((0.0, 1.0, 0.0))
            else:
                # Vertical or angled walls: horizontal tangent strictly IN the wall plane, V strictly world +Z!
                horiz_n = Vector((n.x, n.y, 0.0)).normalized()
                u_ax = Vector((-horiz_n.y, horiz_n.x, 0.0))
                v_ax = Vector((0.0, 0.0, 1.0))
            for l in f.loops:
                l[self.col_layer] = (mat_id, ao, room_id, rough_tag)
                if box_uv:
                    co = l.vert.co
                    l[self.uv_layer].uv = (co.dot(u_ax) * uv_scale, co.dot(v_ax) * uv_scale)

    def add_box(self, x0, x1, y0, y1, z0, z1, M, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5, uv_scale=1.0, bevel=0.0):
        cx, cy, cz = 0.5*(x0+x1), 0.5*(y0+y1), 0.5*(z0+z1)
        sx, sy, sz = abs(x1-x0), abs(y1-y0), abs(z1-z0)
        if sx < 1e-5 or sy < 1e-5 or sz < 1e-5:
            return
        local_m = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
        res = bmesh.ops.create_cube(self.bm, size=1.0, matrix=M @ local_m)
        verts = res["verts"]
        if bevel > 1e-4:
            vset = set(verts)
            edges = [e for e in self.bm.edges if e.verts[0] in vset and e.verts[1] in vset]
            b = bmesh.ops.bevel(self.bm, geom=edges, offset=bevel, segments=1, affect="EDGES", clamp_overlap=True)
            verts = [v for v in (set(verts) | set(b.get("verts", []))) if v.is_valid]
        self._tag_verts(verts, mat_id, ao, room_id, rough_tag, uv_scale)

    def add_quad_prism(self, p0, p1, p2, p3, depth_vec, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5, uv_scale=1.0):
        """Extrudes a 3D quad [p0, p1, p2, p3] along depth_vec into a closed 6-face prism."""
        pts = [Vector(p) for p in (p0, p1, p2, p3)]
        dv = Vector(depth_vec)
        vf = [self.bm.verts.new(p) for p in pts]
        vb = [self.bm.verts.new(p + dv) for p in pts]
        faces_spec = [
            (vf[0], vf[1], vf[2], vf[3]),
            (vb[3], vb[2], vb[1], vb[0]),
            (vf[0], vb[0], vb[1], vf[1]),
            (vf[1], vb[1], vb[2], vf[2]),
            (vf[2], vb[2], vb[3], vf[3]),
            (vf[3], vb[3], vb[0], vf[0]),
        ]
        for fs in faces_spec:
            try:
                self.bm.faces.new(fs)
            except ValueError:
                pass
        verts = vf + vb
        bmesh.ops.recalc_face_normals(self.bm, faces=list({f for v in verts for f in v.link_faces}))
        self._tag_verts(verts, mat_id, ao, room_id, rough_tag, uv_scale)

    def add_tri_prism(self, p0, p1, p2, depth_vec, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5, uv_scale=1.0):
        """Extrudes a 3D triangle [p0, p1, p2] along depth_vec into a closed 5-face watertight prism."""
        pts = [Vector(p) for p in (p0, p1, p2)]
        dv = Vector(depth_vec)
        vf = [self.bm.verts.new(p) for p in pts]
        vb = [self.bm.verts.new(p + dv) for p in pts]
        faces_spec = [
            (vf[0], vf[1], vf[2]),
            (vb[2], vb[1], vb[0]),
            (vf[0], vb[0], vb[1], vf[1]),
            (vf[1], vb[1], vb[2], vf[2]),
            (vf[2], vb[2], vb[0], vf[0]),
        ]
        for fs in faces_spec:
            try:
                self.bm.faces.new(fs)
            except ValueError:
                pass
        verts = vf + vb
        bmesh.ops.recalc_face_normals(self.bm, faces=list({f for v in verts for f in v.link_faces}))
        self._tag_verts(verts, mat_id, ao, room_id, rough_tag, uv_scale)

    def add_cyl(self, pos, r_bot, r_top, depth, segs, M, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5, rot_euler=(0,0,0), uv_scale=2.0):
        rm = Matrix.Translation(pos) @ Matrix.Rotation(rot_euler[2], 4, "Z") @ Matrix.Rotation(rot_euler[1], 4, "Y") @ Matrix.Rotation(rot_euler[0], 4, "X")
        res = bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=segs, radius1=r_bot, radius2=r_top, depth=depth, matrix=M @ rm)
        self._tag_verts(res["verts"], mat_id, ao, room_id, rough_tag, uv_scale)

    def add_lathe(self, pos, profile_rz, segs, M, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5, uv_scale=2.0):
        """Revolves a (radius, z) profile around local +Z (great for stoneware jugs, lamp shades, mugs, pots!)."""
        rings = []
        base_m = M @ Matrix.Translation(pos)
        for r, z in profile_rz:
            ring = []
            for k in range(segs):
                a = 2.0 * math.pi * k / segs
                p = base_m @ Vector((r * math.cos(a), r * math.sin(a), z))
                ring.append(self.bm.verts.new(p))
            rings.append(ring)
        all_v = [v for r in rings for v in r]
        new_f = []
        for i in range(len(rings) - 1):
            r0, r1 = rings[i], rings[i+1]
            for k in range(segs):
                kn = (k + 1) % segs
                try:
                    new_f.append(self.bm.faces.new((r0[k], r0[kn], r1[kn], r1[k])))
                except ValueError:
                    pass
        # Cap bottom & top if radius > 0.002
        if profile_rz[0][0] > 0.002:
            try: new_f.append(self.bm.faces.new(list(reversed(rings[0]))))
            except ValueError: pass
        if profile_rz[-1][0] > 0.002:
            try: new_f.append(self.bm.faces.new(rings[-1]))
            except ValueError: pass
        bmesh.ops.recalc_face_normals(self.bm, faces=new_f)
        self._tag_verts(all_v, mat_id, ao, room_id, rough_tag, uv_scale)

    def add_uv_quad(self, p0, p1, p2, p3, uvs, mat_id, ao=1.0, room_id=0.0, rough_tag=0.5):
        """Explicit single double/front-facing quad with exact custom UVs (used for glass panes!)."""
        vs = [self.bm.verts.new(Vector(p)) for p in (p0, p1, p2, p3)]
        f = self.bm.faces.new(vs)
        f.normal_update()
        for l, uv in zip(f.loops, uvs):
            l[self.uv_layer].uv = uv
            l[self.col_layer] = (mat_id, ao, room_id, rough_tag)

    def add_wall_with_openings(self, p_orig, u_dir, v_dir, n_out, s_min, s_max, z_min, z_max, thickness, openings, mat_id, ao=1.0, room_id=0.0, rough_tag=0.6, uv_scale=0.5, z_top_fn=None, extrude_vec=None):
        """Builds a solid 3D wall with exact rectangular window cutouts (and optional sloped roof top edge z_top_fn(s))."""
        s_cuts = sorted(set([s_min, s_max] + [o[0] for o in openings] + [o[1] for o in openings]))
        z_cuts = sorted(set([z_min, z_max] + [o[2] for o in openings] + [o[3] for o in openings]))
        orig = Vector(p_orig)
        ud = Vector(u_dir)
        vd = Vector(v_dir)
        dv = Vector(extrude_vec) if extrude_vec is not None else (-Vector(n_out) * thickness)
        for i in range(len(s_cuts) - 1):
            sa, sb = s_cuts[i], s_cuts[i+1]
            if sb - sa < 1e-4: continue
            sm = 0.5 * (sa + sb)
            z_cap_a = z_top_fn(sa) if z_top_fn is not None else z_max
            z_cap_b = z_top_fn(sb) if z_top_fn is not None else z_max
            for j in range(len(z_cuts) - 1):
                za, zb = z_cuts[j], z_cuts[j+1]
                if zb - za < 1e-4: continue
                zm = 0.5 * (za + zb)
                in_hole = any(o[0] <= sm <= o[1] and o[2] <= zm <= o[3] for o in openings)
                if in_hole:
                    continue
                if z_top_fn is not None:
                    # Clamp upper corners smoothly to exact sloped roof edge!
                    za_a, za_b = min(za, z_cap_a), min(za, z_cap_b)
                    zb_a, zb_b = min(zb, z_cap_a), min(zb, z_cap_b)
                    if (zb_a - za_a) < 1e-4 and (zb_b - za_b) < 1e-4:
                        continue
                    p0 = orig + ud * sa + vd * zb_a
                    p1 = orig + ud * sb + vd * zb_b
                    p2 = orig + ud * sb + vd * za_b
                    p3 = orig + ud * sa + vd * za_a
                else:
                    p0 = orig + ud * sa + vd * zb
                    p1 = orig + ud * sb + vd * zb
                    p2 = orig + ud * sb + vd * za
                    p3 = orig + ud * sa + vd * za
                self.add_quad_prism(p0, p1, p2, p3, dv, mat_id, ao, room_id, rough_tag, uv_scale)

    def export_hmesh(self, out_path, flip_inside_normals=False):
        bmesh.ops.triangulate(self.bm, faces=self.bm.faces[:])
        self.bm.normal_update()
        # Split vertices per loop so hard architectural corners & per-part materials stay razor sharp!
        verts_out = []
        tris_out = []
        v_idx = 0
        for f in self.bm.faces:
            if len(f.verts) != 3:
                continue
            fn = f.normal
            tri = []
            for l in f.loops:
                co = l.vert.co
                uv = l[self.uv_layer].uv
                col = l[self.col_layer]
                verts_out.append((co.x, co.y, co.z, fn.x, fn.y, fn.z, uv.x, uv.y, col[0], col[1], col[2], col[3]))
                tri.append(v_idx)
                v_idx += 1
            tris_out.append(tri)
        nv, nt = len(verts_out), len(tris_out)
        with open(out_path, "wb") as f:
            f.write(struct.pack("<4sIII", b"HMSH", 1, nv, nt))
            v_arr = np.array(verts_out, dtype="<f4")
            i_arr = np.array(tris_out, dtype="<u4")
            f.write(v_arr.tobytes())
            f.write(i_arr.tobytes())
        print(f"Exported {self.name:22s} -> {out_path} ({nv:,} verts, {nt:,} tris, {os.path.getsize(out_path)/1024:.1f} KB)")
        self.bm.free()


def main():
    clear_scene()
    with open(ARCH_PATH) as f:
        arch = json.load(f)

    fr = arch["frame"]
    M0_e = Vector(fr["M0_eave"]); M1_e = Vector(fr["M1_eave"])
    M2_e = Vector(fr["M2_eave"]); M3_e = Vector(fr["M3_eave"])
    M0_b = Vector(fr["M0_base"]); M1_b = Vector(fr["M1_base"])
    M2_b = Vector(fr["M2_base"]); M3_b = Vector(fr["M3_base"])
    RL   = Vector(fr["Ridge_L"]); RR   = Vector(fr["Ridge_R"])
    MJ   = Vector(fr["M_eave_J"])
    W0_e = Vector(fr["W0_eave"]); W1_e = Vector(fr["W1_eave"])
    W2_e = Vector(fr["W2_eave"]); W3_e = Vector(fr["W3_eave"])
    W2_b = Vector(fr["W2_base"]); W3_b = Vector(fr["W3_base"])

    eA = Vector(fr["eA_dn"])       # Down-right along gable / porch-left wall (M3 -> M0 -> W3)
    eB = Vector(fr["eB"])          # Up-right along long ridge / stone front / WS front-right (M0 -> M1)
    eZ = Vector(fr["eZ"])          # Vertical +Z
    n_stone_F = Vector(fr["n_stone_F"])  # Outward normal of front stone & WS front-right walls
    n_gable_L = Vector(fr["n_gable_L"])  # Outward normal of left gable & WS front-left walls

    # Horizontal axes aligned strictly to the exact 64.2-degree calibrated house walls!
    uB_h = Vector((eB.x, eB.y, 0.0)).normalized()
    uA_h = Vector((eA.x, eA.y, 0.0)).normalized()
    uA_in = -uA_h  # horizontal direction INWARD along gable wall (M0 -> M3, W3 -> W0!)
    # Inward normals of the two visible front walls:
    n_in_F = -n_stone_F
    n_in_L = -n_gable_L

    # Exact plane-Z evaluators for Front Main Roof, Rear Main Roof & Workshop Lean-To Roof
    n_roof_F = (M0_e - RL).cross(RR - RL).normalized()
    if n_roof_F.z < 0: n_roof_F = -n_roof_F
    n_roof_B = (RR - RL).cross(M3_e - RL).normalized()
    if n_roof_B.z < 0: n_roof_B = -n_roof_B
    n_ws_r = (W3_e - W0_e).cross(W2_e - W3_e).normalized()
    if n_ws_r.z < 0: n_ws_r = -n_ws_r

    def plane_z(xy_pt, p0, nrm):
        return p0.z - (nrm.x * (xy_pt.x - p0.x) + nrm.y * (xy_pt.y - p0.y)) / nrm.z

    def ws_roof_z(xy_pt, margin=0.06):
        return plane_z(xy_pt, W0_e, n_ws_r) - margin

    def main_roof_z(xy_pt, margin=0.10):
        return min(plane_z(xy_pt, RL, n_roof_F), plane_z(xy_pt, RL, n_roof_B)) - margin

    # Dimensions in wall coordinates:
    L_main = (M1_e - M0_e).length       # ~7.08 m along eB
    W_main = (M0_e - M3_e).length       # ~4.15 m along eA
    H_main = float(fr["h_stone_wall"])  # ~1.97 m eave height
    L_ws   = (W2_e - W3_e).length       # ~4.96 m along eB
    D_ws   = (W3_e - MJ).length         # ~2.25 m projection in front of stone wall
    H_ws   = float(fr["h_ws_front"])    # ~1.74 m front workshop eave height

    # Organize calibrated windows by name
    wins = {w["name"]: w for w in arch["windows"]}

    # =========================================================================
    # 1. FULL 3D WATERTIGHT EXTERIOR HOUSE MASSING (`scene03_house_massing.hmesh`)
    #    Complete 4-sided stone cottage + hidden back walls + front/rear pitched roof
    #    + chimney stack + timber/corrugated workshop lean-to, with REAL cutouts for W1..W4!
    #    Every single wall extrudes strictly along the true calibrated house axes (eA, eB)
    #    and seals tightly up into the roof soffits -> 100% WATERTIGHT from all 360 degrees!
    # =========================================================================
    mb_mass = MeshBuilder("HouseMassing")
    WALL_STONE_T = 0.36
    WALL_WS_T    = 0.14
    eB_in = eB.normalized()
    eA_in = -eA.normalized()  # M0 -> M3 (inward from front stone wall!)

    # 1A. Main Stone Croft — Front Wall (M0 -> M1) with exact cutout for W1!
    w1 = wins["W1"]
    w1_v = Vector(w1["v_wall"])
    mb_mass.add_wall_with_openings(
        M0_e, eB, w1_v, n_stone_F,
        0.0, L_main, -H_main - 0.65, 0.08, WALL_STONE_T,
        [(w1["s0"], w1["s1"], w1["z_bot"], w1["z_top"])],
        mat_id=0.10, ao=0.90, rough_tag=0.82, uv_scale=0.55,
        extrude_vec=eA_in * WALL_STONE_T
    )
    # 1B. Left Stone Gable Wall (M3 -> M0) + Right Stone Gable Wall (M1 -> M2) + Watertight Triangular Gable Peaks!
    mb_mass.add_quad_prism(M3_e + Vector((0,0,0.06)), M0_e + Vector((0,0,0.06)), M0_b - Vector((0,0,0.65)), M3_b - Vector((0,0,0.65)), eB_in * WALL_STONE_T, mat_id=0.10, ao=0.88, rough_tag=0.84, uv_scale=0.55)
    mb_mass.add_quad_prism(M1_e + Vector((0,0,0.06)), M2_e + Vector((0,0,0.06)), M2_b - Vector((0,0,0.65)), M1_b - Vector((0,0,0.65)), -eB_in * WALL_STONE_T, mat_id=0.10, ao=0.85, rough_tag=0.84, uv_scale=0.55)
    # Watertight 5-face triangular stone gable peaks overlapping -0.06m into the lower walls & rising cleanly to RL / RR!
    mb_mass.add_tri_prism(M3_e - Vector((0,0,0.06)), M0_e - Vector((0,0,0.06)), RL - Vector((0,0,0.02)), eB_in * WALL_STONE_T, mat_id=0.10, ao=0.92, rough_tag=0.84, uv_scale=0.55)
    mb_mass.add_tri_prism(M1_e - Vector((0,0,0.06)), M2_e - Vector((0,0,0.06)), RR - Vector((0,0,0.02)), -eB_in * WALL_STONE_T, mat_id=0.10, ao=0.88, rough_tag=0.84, uv_scale=0.55)

    # 1C. HIDDEN Rear Stone Wall (M2 -> M3) — seals cleanly flush against the rear pitched roof soffit (zero poke-through!)
    mb_mass.add_quad_prism(M2_e - Vector((0,0,0.03)), M3_e - Vector((0,0,0.03)), M3_b - Vector((0,0,0.65)), M2_b - Vector((0,0,0.65)), -eA_in * WALL_STONE_T, mat_id=0.10, ao=0.85, rough_tag=0.84, uv_scale=0.55)

    # 1D. Full Pitched Roof (Front Slope: slate left half + corrugated right half; Hidden Rear Slope!)
    eave_ov = 0.24
    gable_ov = 0.14
    sF_dir = (M0_e - RL).normalized()
    sB_dir = (M3_e - RL).normalized()
    # Front roof split: left 54% wet Scottish slate (mat=0.30), right 46% mossy corrugated iron (mat=0.50)
    RL_o = RL - eB * gable_ov
    RR_o = RR + eB * gable_ov
    RM_r = RL.lerp(RR, 0.54)
    M0_o = M0_e - eB * gable_ov + sF_dir * eave_ov
    M1_o = M1_e + eB * gable_ov + sF_dir * eave_ov
    MM_f = M0_e.lerp(M1_e, 0.54) + sF_dir * eave_ov
    mb_mass.add_quad_prism(RL_o, RM_r, MM_f, M0_o, -n_roof_F * 0.14, mat_id=0.30, ao=0.96, rough_tag=0.42, uv_scale=0.85)
    mb_mass.add_quad_prism(RM_r, RR_o, M1_o, MM_f, -n_roof_F * 0.14, mat_id=0.50, ao=0.95, rough_tag=0.38, uv_scale=0.85)
    # Hidden rear pitched roof slope (complete solid rear roof!)
    M3_o = M3_e - eB * gable_ov + sB_dir * eave_ov
    M2_o = M2_e + eB * gable_ov + sB_dir * eave_ov
    mb_mass.add_quad_prism(RR_o, RL_o, M3_o, M2_o, -n_roof_B * 0.14, mat_id=0.30, ao=0.92, rough_tag=0.45, uv_scale=0.85)

    # 1E. Stone Chimney Stack + Clay Chimney Pot aligned strictly to photographic chimney silhouette & smoke lip [0.332, 15.0, -0.114]!
    M_chim = make_basis(RL + Vector((0.12, -0.34, -0.38)), uB_h, uA_h, eZ)
    mb_mass.add_box(-0.27, 0.27, -0.33, 0.33, -0.62, 0.68, M_chim, mat_id=0.10, ao=0.92, rough_tag=0.85, uv_scale=0.7)
    mb_mass.add_box(-0.32, 0.32, -0.38, 0.38, 0.66, 0.80, M_chim, mat_id=0.10, ao=0.96, rough_tag=0.82, uv_scale=0.7)
    mb_mass.add_cyl(Vector((0.0, -0.10, 0.98)), 0.12, 0.10, 0.40, 16, M_chim, mat_id=0.30, ao=0.94, rough_tag=0.78)

    # 1F. Timber & Corrugated Workshop Lean-To Extension (with exact cutouts for W2, W3La, W3Lb, W3R, W4!)
    w2, w3la, w3lb, w3r, w4 = wins["W2"], wins["W3La"], wins["W3Lb"], wins["W3R"], wins["W4"]
    # Exact sloped top-edge z_local(s) along the porch front-left wall (MJ + s*eA) so it stops FLUSH under the sloped workshop roof!
    w2_v = Vector(w2["v_wall"])
    def porch_fl_top(s):
        p_xy = MJ + eA * s
        return (ws_roof_z(p_xy, margin=0.015) - p_xy.z) / max(w2_v.z, 1e-4)

    mb_mass.add_wall_with_openings(
        MJ, eA, w2_v, n_gable_L,
        -0.02, D_ws + 0.02, -H_ws - 0.85, 0.25, WALL_WS_T,
        [
            (w2["s0"],   w2["s1"],   w2["z_bot"],   w2["z_top"]),
            (w3la["s0"], w3la["s1"], w3la["z_bot"], w3la["z_top"]),
            (w3lb["s0"], w3lb["s1"], w3lb["z_bot"], w3lb["z_top"]),
        ],
        mat_id=0.70, ao=0.85, rough_tag=0.78, uv_scale=0.8,
        z_top_fn=porch_fl_top, extrude_vec=eB_in * WALL_WS_T
    )
    # Front-Right Workshop Wall (W3 -> W2): left 58% dark timber (around W3R), right 42% blue-grey corrugated steel (around W4)!
    split_s = 0.5 * (w3r["s1"] + w4["s0"])
    mb_mass.add_wall_with_openings(
        W3_e, eB, Vector(w3r["v_wall"]), n_stone_F,
        -0.02, split_s, -H_ws - 0.65, -0.01, WALL_WS_T,
        [(w3r["s0"], w3r["s1"], w3r["z_bot"], w3r["z_top"])],
        mat_id=0.70, ao=0.88, rough_tag=0.76, uv_scale=0.8,
        extrude_vec=eA_in * WALL_WS_T
    )
    mb_mass.add_wall_with_openings(
        W3_e, eB, Vector(w4["v_wall"]), n_stone_F,
        split_s, L_ws + 0.02, -H_ws - 0.65, -0.01, WALL_WS_T,
        [(w4["s0"], w4["s1"], w4["z_bot"], w4["z_top"])],
        mat_id=0.90, ao=0.90, rough_tag=0.52, uv_scale=1.2,
        extrude_vec=eA_in * WALL_WS_T
    )
    # Hidden Far-Right End Wall of Workshop (W1 -> W2) trimmed FLUSH to sloped roof edge (W1_e -> W2_e)!
    W1_b = W1_e - Vector((0, 0, H_ws + 0.95))
    mb_mass.add_quad_prism(W2_e - Vector((0,0,0.02)), W1_e - Vector((0,0,0.02)), W1_b, W2_b - Vector((0,0,0.65)), -eB_in * WALL_WS_T, mat_id=0.90, ao=0.86, rough_tag=0.56, uv_scale=1.0)
    # Workshop Lean-to Sloped Corrugated Roof (W0_e -> W1_e -> W2_e -> W3_e)
    mb_mass.add_quad_prism(W0_e - eB*0.08, W1_e + eB*0.14, W2_e + eB*0.14 + eA*0.14, W3_e - eB*0.08 + eA*0.14, -n_ws_r * 0.10, mat_id=0.50, ao=0.94, rough_tag=0.35, uv_scale=0.9)

    mb_mass.export_hmesh(f"{OUT_DIR}/scene03_house_massing.hmesh")

    # =========================================================================
    # 2. SUPER-DETAILED 3D WINDOW FRAMES, REVEALS, SILLS & MULLIONS (`scene03_window_frames.hmesh`)
    #    & 4. REAL 3D GLASS PANES (`scene03_window_glass.hmesh`)
    # =========================================================================
    mb_frm = MeshBuilder("WindowFrames")
    mb_gls = MeshBuilder("WindowGlass")

    def build_window_carpentry(ws):
        name = ws["name"]
        orig = Vector(ws["origin"])
        ud = Vector(ws["u_wall"])
        vd = Vector(ws["v_wall"])
        no = Vector(ws["n_wall"])  # outward toward camera
        ni = -no                   # inward into room
        s0, s1 = ws["s0"], ws["s1"]
        zb, zt = ws["z_bot"], ws["z_top"]
        rec = ws["recess_m"]
        room_tag = 0.0 if name == "W1" else (0.35 if name == "W2" else 0.80)

        def pt(s, z, d_in=0.0):
            return orig + ud * s + vd * z + ni * d_in

        def add_bar(sa, sb, za, zb_l, d_front, d_back, mat_id, ao=0.90, rgh=0.65):
            p0 = pt(sa, zb_l, d_front)
            p1 = pt(sb, zb_l, d_front)
            p2 = pt(sb, za,   d_front)
            p3 = pt(sa, za,   d_front)
            mb_frm.add_quad_prism(p0, p1, p2, p3, ni * (d_back - d_front), mat_id, ao, room_tag, rgh, uv_scale=2.2)

        if name == "W1":
            # Deep 0.34m dressed Scottish sandstone reveal (strictly flush inside opening [s0, s1]!)
            t_rev = 0.026
            # Inner stone reveal lining (depth +0.005 -> 0.34m)
            add_bar(s0, s0 + t_rev, zb, zt, 0.005, rec, mat_id=0.10, ao=0.72, rgh=0.84)
            add_bar(s1 - t_rev, s1, zb, zt, 0.005, rec, mat_id=0.10, ao=0.76, rgh=0.84)
            add_bar(s0, s1, zt - 0.032, zt, 0.005, rec, mat_id=0.10, ao=0.68, rgh=0.84)
            # Weathered sandstone projecting sill (flush width, projects cleanly proud in 3D orbit!)
            add_bar(s0 - 0.025, s1 + 0.025, zb - 0.042, zb + 0.020, -0.048, rec + 0.04, mat_id=0.10, ao=0.88, rgh=0.80)
            # Recessed timber sash outer box frame (at depth 0.14 -> 0.23m)
            sf = 0.030
            add_bar(s0 + t_rev, s0 + t_rev + sf, zb + 0.02, zt - 0.03, 0.14, 0.23, mat_id=0.65, ao=0.78, rgh=0.68)
            add_bar(s1 - t_rev - sf, s1 - t_rev, zb + 0.02, zt - 0.03, 0.14, 0.23, mat_id=0.65, ao=0.80, rgh=0.68)
            add_bar(s0 + t_rev, s1 - t_rev, zt - 0.03 - sf, zt - 0.03, 0.14, 0.23, mat_id=0.65, ao=0.74, rgh=0.68)
            add_bar(s0 + t_rev, s1 - t_rev, zb + 0.02, zb + 0.02 + sf, 0.14, 0.23, mat_id=0.65, ao=0.84, rgh=0.68)
            # Authentic 1-over-1 Scottish stepped meeting rail (matches photo exactly!)
            zm = zt - (zt - zb) * ws["transoms_frac"][0]
            add_bar(s0 + t_rev, s1 - t_rev, zm - 0.015, zm + 0.015, 0.140, 0.215, mat_id=0.65, ao=0.86, rgh=0.66)
            # Optional vertical muntins if specified (empty for authentic 1-over-1 sash!)
            m_list = sorted(ws["mullions_frac"])
            for mf in m_list:
                sm = s0 + (s1 - s0) * mf
                add_bar(sm - 0.010, sm + 0.010, zm, zt - 0.03, 0.145, 0.180, mat_id=0.65, ao=0.84, rgh=0.66)
                add_bar(sm - 0.010, sm + 0.010, zb + 0.02, zm, 0.175, 0.210, mat_id=0.65, ao=0.80, rgh=0.66)
            # Individual glass panes (upper sash at d=0.165, lower sash recessed at d=0.195!)
            f_bounds = [0.0] + m_list + [1.0]
            for bi in range(len(f_bounds) - 1):
                pa_s = s0 + (s1 - s0) * f_bounds[bi] + (t_rev + sf*0.8 if bi == 0 else 0.008)
                pb_s = s0 + (s1 - s0) * f_bounds[bi+1] - (t_rev + sf*0.8 if bi == len(f_bounds)-2 else 0.008)
                for (za, zb_p, dg) in [(zm + 0.012, zt - 0.03 - sf*0.8, 0.165), (zb + 0.02 + sf*0.8, zm - 0.012, 0.195)]:
                    mb_gls.add_uv_quad(
                        pt(pa_s, zb_p, dg), pt(pb_s, zb_p, dg), pt(pb_s, za, dg), pt(pa_s, za, dg),
                        [(0,0), (1,0), (1,1), (0,1)], mat_id=0.10, ao=1.0, room_id=room_tag, rough_tag=0.18
                    )

        elif name == "W2":
            # Porch Door Transom Window: proud dark creosoted outer casing + overhanging drip sill + inner putty rebate + central mullion!
            cf = 0.028
            # Proud dark outer casing surround (-0.028 -> +0.14m)
            add_bar(s0 - 0.024, s0 + cf, zb - 0.012, zt + 0.024, -0.026, rec, mat_id=0.35, ao=0.84, rgh=0.72)
            add_bar(s1 - cf, s1 + 0.024, zb - 0.012, zt + 0.024, -0.026, rec, mat_id=0.35, ao=0.86, rgh=0.72)
            add_bar(s0 - 0.024, s1 + 0.024, zt - cf, zt + 0.024, -0.026, rec, mat_id=0.35, ao=0.80, rgh=0.72)
            # Overhanging sloped wooden drip sill projecting 0.065m proud (catches REAL warm Porch Lamp light spill!)
            add_bar(s0 - 0.036, s1 + 0.036, zb - 0.034, zb + 0.016, -0.065, rec + 0.03, mat_id=0.35, ao=0.92, rgh=0.62)
            # Inner slim weathered putty sash rebate & central vertical mullion
            add_bar(s0 + cf, s1 - cf, zb + 0.016, zb + 0.034, 0.015, 0.085, mat_id=0.65, ao=0.88, rgh=0.64)
            add_bar(s0 + cf, s1 - cf, zt - cf - 0.016, zt - cf, 0.015, 0.085, mat_id=0.65, ao=0.82, rgh=0.64)
            sm = s0 + (s1 - s0) * ws["mullions_frac"][0]
            add_bar(sm - 0.013, sm + 0.013, zb + 0.016, zt - cf, 0.008, 0.095, mat_id=0.65, ao=0.88, rgh=0.64)
            # 2 individual translucent glass panes seated at d=0.052m!
            for (pa_s, pb_s) in [(s0 + cf*0.9, sm - 0.010), (sm + 0.010, s1 - cf*0.9)]:
                mb_gls.add_uv_quad(
                    pt(pa_s, zt - cf*1.1, 0.052), pt(pb_s, zt - cf*1.1, 0.052),
                    pt(pb_s, zb + 0.024,  0.052), pt(pa_s, zb + 0.024,  0.052),
                    [(0,0), (1,0), (1,1), (0,1)], mat_id=0.25, ao=1.0, room_id=room_tag, rough_tag=0.24
                )

        elif name == "W4":
            # Corrugated-Wall Workshop Crittall-Style Iron & Dark Timber Window (matches base photo razor-thin dark bars!):
            # Deep dark creosoted outer casing, weathered dark drip sill, ultra-slim wrought-iron glazing bars (NO chunky tan beams!)
            cf = 0.020
            sill_proj = -0.048
            stool_in  = rec + 0.14
            # Recessed dark creosoted outer casing surround
            add_bar(s0 - 0.014, s0 + cf, zb, zt + 0.016, 0.002, rec + 0.02, mat_id=0.35, ao=0.66, rgh=0.76)
            add_bar(s1 - cf, s1 + 0.014, zb, zt + 0.016, 0.002, rec + 0.02, mat_id=0.35, ao=0.68, rgh=0.76)
            add_bar(s0 - 0.014, s1 + 0.014, zt - cf, zt + 0.016, 0.002, rec + 0.02, mat_id=0.35, ao=0.60, rgh=0.76)
            # Weathered dark damp timber/slate drip sill + deep interior windowsill
            add_bar(s0 - 0.020, s1 + 0.020, zb - 0.028, zb + 0.016, sill_proj, stool_in, mat_id=0.35, ao=0.82, rgh=0.52)
            # Ultra-slim recessed dark glazing stops (does NOT eat into the glass like chunky tan rebates!)
            add_bar(s0 + cf, s1 - cf, zb + 0.016, zb + 0.024, 0.042, 0.072, mat_id=0.35, ao=0.72, rgh=0.68)
            add_bar(s0 + cf, s1 - cf, zt - cf - 0.008, zt - cf, 0.042, 0.072, mat_id=0.35, ao=0.66, rgh=0.68)
            # Left vertical bar (mf=0.340): razor-thin dark weathered Crittall iron T-bar (11mm wide!)
            # Right vertical stile (mf=0.696): slim dark weathered timber/iron casement divider (18mm wide!)
            m_list = sorted(ws["mullions_frac"])
            for mi, mf in enumerate(m_list):
                sm = s0 + (s1 - s0) * mf
                if mi == 0:
                    add_bar(sm - 0.0055, sm + 0.0055, zb + 0.016, zt - cf, 0.040, 0.068, mat_id=0.88, ao=0.78, rgh=0.44)
                else:
                    add_bar(sm - 0.0090, sm + 0.0090, zb + 0.016, zt - cf, 0.028, 0.078, mat_id=0.35, ao=0.74, rgh=0.64)
            # Horizontal Crittall iron glazing bar across left two bays (10mm tall!)
            for bt in ws["bay_transoms"]:
                sa = s0 + (s1 - s0) * bt["f0"] + cf * 0.8
                sb = s0 + (s1 - s0) * bt["f1"]
                zm = zt - (zt - zb) * bt["z_frac"]
                add_bar(sa, sb, zm - 0.0050, zm + 0.0050, 0.040, 0.068, mat_id=0.88, ao=0.80, rgh=0.44)

            # Build individual glass panes per bay seated right behind the slim iron bars (d=0.056m)
            f_bounds = [0.0] + m_list + [1.0]
            for bi in range(len(f_bounds) - 1):
                f0, f1 = f_bounds[bi], f_bounds[bi+1]
                pa_s = s0 + (s1 - s0) * f0 + (cf*0.85 if bi == 0 else (0.005 if bi == 1 else 0.008))
                pb_s = s0 + (s1 - s0) * f1 - (cf*0.85 if bi == len(f_bounds)-2 else (0.005 if bi == 0 else 0.008))
                z_splits = [zb + 0.020, zt - cf*1.05]
                for bt in ws["bay_transoms"]:
                    fmid = 0.5 * (f0 + f1)
                    if bt["f0"] - 0.01 <= fmid <= bt["f1"] + 0.01:
                        zm = zt - (zt - zb) * bt["z_frac"]
                        z_splits = [zb + 0.020, zm - 0.0045, zm + 0.0045, zt - cf*1.05]
                        break
                if len(z_splits) == 2:
                    za, zb_p = z_splits[0], z_splits[1]
                    mb_gls.add_uv_quad(
                        pt(pa_s, zb_p, 0.056), pt(pb_s, zb_p, 0.056), pt(pb_s, za, 0.056), pt(pa_s, za, 0.056),
                        [(0,0), (1,0), (1,1), (0,1)], mat_id=0.50, ao=1.0, room_id=room_tag, rough_tag=0.15
                    )
                else:
                    for (za, zb_p) in [(z_splits[0], z_splits[1]), (z_splits[2], z_splits[3])]:
                        mb_gls.add_uv_quad(
                            pt(pa_s, zb_p, 0.056), pt(pb_s, zb_p, 0.056), pt(pb_s, za, 0.056), pt(pa_s, za, 0.056),
                            [(0,0), (1,0), (1,1), (0,1)], mat_id=0.50, ao=1.0, room_id=room_tag, rough_tag=0.15
                        )

        else:
            # Timber Workshop Windows (W3La, W3Lb, W3R):
            # Dark weathered outer timber framing, sloped drip sill + deep interior wooden window stool,
            # slender weathered slate-putty mullions & crisp horizontal glazing bars!
            cf = 0.024
            sill_proj = -0.052
            stool_in  = rec + 0.14  # deep interior wooden windowsill for mugs/jars/tools!
            # Outer stiles & head
            add_bar(s0 - 0.018, s0 + cf, zb, zt + 0.020, -0.018, rec + 0.02, mat_id=0.35, ao=0.80, rgh=0.72)
            add_bar(s1 - cf, s1 + 0.018, zb, zt + 0.020, -0.018, rec + 0.02, mat_id=0.35, ao=0.82, rgh=0.72)
            add_bar(s0 - 0.018, s1 + 0.018, zt - cf, zt + 0.020, -0.018, rec + 0.02, mat_id=0.35, ao=0.74, rgh=0.72)
            # Sloped exterior drip sill + deep interior stool
            add_bar(s0 - 0.024, s1 + 0.024, zb - 0.030, zb + 0.018, sill_proj, stool_in, mat_id=0.35, ao=0.86, rgh=0.62)
            # Slim weathered sash rebates
            add_bar(s0 + cf, s1 - cf, zb + 0.018, zb + 0.028, 0.022, 0.082, mat_id=0.65, ao=0.82, rgh=0.64)
            add_bar(s0 + cf, s1 - cf, zt - cf - 0.010, zt - cf, 0.022, 0.082, mat_id=0.65, ao=0.78, rgh=0.64)
            # Slender vertical mullions at exact calibrated fractions (19mm wide!)
            m_list = sorted(ws["mullions_frac"])
            for mf in m_list:
                sm = s0 + (s1 - s0) * mf
                add_bar(sm - 0.0095, sm + 0.0095, zb + 0.016, zt - cf, 0.018, 0.084, mat_id=0.65, ao=0.82, rgh=0.64)
            # Small weathered iron casement latch on W3Lb left stile!
            if name == "W3Lb":
                add_bar(s0 + cf - 0.005, s0 + cf + 0.022, 0.5*(zb+zt) - 0.025, 0.5*(zb+zt) + 0.025, -0.012, 0.03, mat_id=0.90, ao=0.92, rgh=0.45)
            # Bay-specific slim horizontal glazing bars (12mm tall!)
            for bt in ws["bay_transoms"]:
                sa = s0 + (s1 - s0) * bt["f0"]
                sb = s0 + (s1 - s0) * bt["f1"]
                zm = zt - (zt - zb) * bt["z_frac"]
                add_bar(sa, sb, zm - 0.006, zm + 0.006, 0.024, 0.076, mat_id=0.65, ao=0.82, rgh=0.64)

            # Build individual glass panes per bay (preserving exact [0..1] UVs per pane for corner condensation!)
            f_bounds = [0.0] + m_list + [1.0]
            for bi in range(len(f_bounds) - 1):
                f0, f1 = f_bounds[bi], f_bounds[bi+1]
                pa_s = s0 + (s1 - s0) * f0 + (cf*0.85 if bi == 0 else 0.008)
                pb_s = s0 + (s1 - s0) * f1 - (cf*0.85 if bi == len(f_bounds)-2 else 0.008)
                # Check if this bay has a horizontal glazing bar
                z_splits = [zb + 0.022, zt - cf*1.05]
                for bt in ws["bay_transoms"]:
                    fmid = 0.5 * (f0 + f1)
                    if bt["f0"] - 0.01 <= fmid <= bt["f1"] + 0.01:
                        zm = zt - (zt - zb) * bt["z_frac"]
                        z_splits = [zb + 0.022, zm - 0.0055, zm + 0.0055, zt - cf*1.05]
                        break
                if len(z_splits) == 2:
                    za, zb_p = z_splits[0], z_splits[1]
                    mb_gls.add_uv_quad(
                        pt(pa_s, zb_p, 0.055), pt(pb_s, zb_p, 0.055), pt(pb_s, za, 0.055), pt(pa_s, za, 0.055),
                        [(0,0), (1,0), (1,1), (0,1)], mat_id=0.50, ao=1.0, room_id=room_tag, rough_tag=0.16
                    )
                else:
                    for (za, zb_p) in [(z_splits[0], z_splits[1]), (z_splits[2], z_splits[3])]:
                        mb_gls.add_uv_quad(
                            pt(pa_s, zb_p, 0.055), pt(pb_s, zb_p, 0.055), pt(pb_s, za, 0.055), pt(pa_s, za, 0.055),
                            [(0,0), (1,0), (1,1), (0,1)], mat_id=0.50, ao=1.0, room_id=room_tag, rough_tag=0.16
                        )

    for ws in arch["windows"]:
        build_window_carpentry(ws)

    mb_frm.export_hmesh(f"{OUT_DIR}/scene03_window_frames.hmesh")
    mb_gls.export_hmesh(f"{OUT_DIR}/scene03_window_glass.hmesh")

    # =========================================================================
    # 3. SUPER-DETAILED, EXCEPTIONALLY REALISTIC 3D COTTAGE & WORKSHOP INTERIOR (`scene03_interior.hmesh`)
    #    Material IDs (vcol.r):
    #      0.05: Warm lime-washed rough stone/plaster interior walls
    #      0.15: Aged dark oak ceiling joists, rafters, porch boarding & timber trim
    #      0.18: Warm oiled scarred timber workbench / farmhouse table / chairs / floorboards
    #      0.22: Worn grey Scottish flagstone floor & hearth stone
    #      0.28: Cast-iron wood stove, bench vise & dark iron hardware
    #      0.35: Exposed corrugated metal roof underside (workshop ceiling)
    #      0.42: Dark waxed Highland oilskin raincoat & wool scarf
    #      0.48: Woven oatmeal-linen / tartan curtain & coiled hemp rope
    #      0.55: Aged cloth-bound books & timber tool crates
    #      0.58: Terracotta flowerpots
    #      0.62: Glazed cream stoneware jugs, ceramic mugs, enamel pitcher & plates
    #      0.72: Aged warm brass storm lantern, kerosene lamp & mantel clock
    #      0.75: Galvanized metal watering can, tin bucket, hand saw & steel tools
    #      0.78: Tinted amber/green glass bottles & varnish jars
    #      0.92: Emissive warm tungsten lamp bulbs (Porch W2 lamp & Workshop task lamp!)
    #      0.96: Emissive glowing peat-fire hearth embers!
    # =========================================================================
    mb_int = MeshBuilder("CottageInterior")

    # --- ROOM 1: MAIN STONE CROFT INTERIOR (behind W1 stone sash!) ---
    # Strictly aligned to the exact perspective-calibrated cottage axes (eB, -eA, eZ) so EVERY interior edge
    # (floor, ceiling joists, dresser, table) converges 100% to vpB & vpA alongside every window & roof eave!
    eA_in = -eA
    INSET_R1 = WALL_STONE_T + 0.08
    r1_orig = M0_b + eB * INSET_R1 + eA_in * INSET_R1 + Vector((0.0, 0.0, 0.06))
    M_r1 = make_basis(r1_orig, eB, eA_in, eZ)
    R1_L = L_main - 2.0 * INSET_R1
    R1_D = W_main - 2.0 * INSET_R1
    # Keep ceiling cleanly below front/rear eaves (parallel to exact eave slope M0_e -> M1_e!)
    R1_H = H_main - 0.14

    # Floor (flagstones) & Ceiling boarding + 6 exposed dark oak ceiling joists
    mb_int.add_box(0.0, R1_L, 0.0, R1_D, -0.06, 0.0, M_r1, mat_id=0.22, ao=0.62, room_id=0.0, rough_tag=0.78, uv_scale=0.9)
    mb_int.add_box(0.0, R1_L, 0.0, R1_D, R1_H, R1_H + 0.06, M_r1, mat_id=0.15, ao=0.68, room_id=0.0, rough_tag=0.74, uv_scale=1.1)
    for ji in range(7):
        jx = 0.30 + ji * ((R1_L - 0.60) / 6.0)
        mb_int.add_box(jx - 0.070, jx + 0.070, 0.0, R1_D, R1_H - 0.17, R1_H, M_r1, mat_id=0.15, ao=0.58, room_id=0.0, rough_tag=0.76, bevel=0.008)

    # Interior lime-washed plaster/stone walls (strictly inset INSIDE stone massing walls!)
    mb_int.add_box(0.0, R1_L, R1_D - 0.04, R1_D, 0.0, R1_H, M_r1, mat_id=0.05, ao=0.72, room_id=0.0, rough_tag=0.88, uv_scale=0.65)
    mb_int.add_box(0.0, 0.04, 0.0, R1_D, 0.0, R1_H, M_r1, mat_id=0.05, ao=0.70, room_id=0.0, rough_tag=0.88, uv_scale=0.65)
    mb_int.add_box(R1_L - 0.04, R1_L, 0.0, R1_D, 0.0, R1_H, M_r1, mat_id=0.05, ao=0.68, room_id=0.0, rough_tag=0.88, uv_scale=0.65)
    # Dark oak baseboards
    mb_int.add_box(0.04, R1_L - 0.04, R1_D - 0.07, R1_D - 0.04, 0.0, 0.14, M_r1, mat_id=0.15, ao=0.45, room_id=0.0, rough_tag=0.72)

    # Stone Fireplace & Glowing Peat Hearth on Left Chimney Gable Wall (x=0.0, y=1.15..2.35)
    mb_int.add_box(0.0, 0.42, 0.95, 1.32, 0.0, 1.35, M_r1, mat_id=0.22, ao=0.68, room_id=0.0, rough_tag=0.86)
    mb_int.add_box(0.0, 0.42, 2.18, 2.55, 0.0, 1.35, M_r1, mat_id=0.22, ao=0.68, room_id=0.0, rough_tag=0.86)
    mb_int.add_box(0.0, 0.46, 0.90, 2.60, 1.32, 1.48, M_r1, mat_id=0.15, ao=0.78, room_id=0.0, rough_tag=0.72, bevel=0.012) # timber mantel
    mb_int.add_box(0.0, 0.44, 0.98, 2.52, 1.48, R1_H, M_r1, mat_id=0.05, ao=0.75, room_id=0.0, rough_tag=0.86) # chimney breast
    # Cast-iron hearth stove + glowing peat embers!
    mb_int.add_box(0.06, 0.46, 1.44, 2.06, 0.06, 0.68, M_r1, mat_id=0.28, ao=0.65, room_id=0.0, rough_tag=0.58, bevel=0.01)
    mb_int.add_cyl(Vector((0.24, 1.75, 1.05)), 0.075, 0.075, 0.80, 12, M_r1, mat_id=0.28, ao=0.65, room_id=0.0, rough_tag=0.56) # flue pipe
    mb_int.add_box(0.32, 0.48, 1.54, 1.96, 0.22, 0.50, M_r1, mat_id=0.96, ao=1.0, room_id=0.0, rough_tag=0.20) # glowing peat ember window!

    # Map W1 window center into Room 1 local coordinates so Marso scanned props, curtain, table & dresser align RIGHT IN VIEW through W1!
    w1_ctr_w = 0.25 * sum((Vector(c) for c in w1["corners_w"]), Vector((0,0,0)))
    w1_loc = M_r1.inverted() @ w1_ctr_w
    w1_x = float(w1_loc.x)
    w1_sill_z = float((M_r1.inverted() @ Vector(w1["corners_w"][3])).z)
    w1_top_z  = float((M_r1.inverted() @ Vector(w1["corners_w"][0])).z)
    print(f"Room 1 W1 local: x={w1_x:.2f}m, sill_z={w1_sill_z:.2f}m, top_z={w1_top_z:.2f}m")

    # Inner dressed stone window sill shelf inside W1 (for real Marso ceramic_jug_glazed!)
    mb_int.add_box(w1_x - 0.28, w1_x + 0.28, -0.02, 0.24, w1_sill_z - 0.04, w1_sill_z + 0.015, M_r1, mat_id=0.22, ao=0.80, room_id=0.0, rough_tag=0.82)

    # Pleated woven oatmeal-linen curtain hanging gracefully down the left jamb of W1!
    for pi in range(5):
        cx_p = (w1_x - 0.26) + pi * 0.030
        cy_p = 0.06 + (0.020 if pi % 2 == 0 else 0.0)
        mb_int.add_box(cx_p - 0.017, cx_p + 0.017, cy_p, cy_p + 0.024, w1_sill_z - 0.16, w1_top_z + 0.06, M_r1, mat_id=0.48, ao=0.82 - 0.04*(pi%2), room_id=0.0, rough_tag=0.90)

    # Rustic oak farmhouse table directly behind W1 (dressed with real Marso scanned pitcher, teapot, enamel mug & ceramic plate!)
    tx, ty = w1_x + 0.12, 1.25
    mb_int.add_box(tx - 0.65, tx + 0.65, ty - 0.42, ty + 0.42, 0.72, 0.77, M_r1, mat_id=0.18, ao=0.86, room_id=0.0, rough_tag=0.62, bevel=0.008)
    for lx in (-0.56, 0.56):
        for ly in (-0.34, 0.34):
            mb_int.add_box(tx+lx-0.035, tx+lx+0.035, ty+ly-0.035, ty+ly+0.035, 0.0, 0.72, M_r1, mat_id=0.18, ao=0.62, room_id=0.0, rough_tag=0.68)

    # Highland Croft Dresser / Shelving on the far back wall (dressed with real Marso scanned plates & carved chest!)
    dx0, dx1 = w1_x - 0.55, w1_x + 1.15
    mb_int.add_box(dx0, dx1, R1_D - 0.44, R1_D - 0.05, 0.0, 0.78, M_r1, mat_id=0.15, ao=0.68, room_id=0.0, rough_tag=0.70)
    for sx in (dx0, dx1 - 0.04):
        mb_int.add_box(sx, sx + 0.04, R1_D - 0.30, R1_D - 0.05, 0.78, 1.78, M_r1, mat_id=0.15, ao=0.68, room_id=0.0)
    for sz in (1.08, 1.38, 1.66, 1.78):
        mb_int.add_box(dx0, dx1, R1_D - 0.30, R1_D - 0.05, sz - 0.03, sz, M_r1, mat_id=0.15, ao=0.74, room_id=0.0)

    # --- ROOM 2: TIMBER LEAN-TO PORCH & HIGHLAND WORKSHOP (seen through W2, W3La, W3Lb, W3R, W4!) ---
    # Strictly aligned to the exact perspective-calibrated workshop axes (eB, -eA, eZ) so EVERY interior line
    # (workbench, dark pegboard wall panel, high shelf, doorway lintel & floor) converges 100% to vpB & vpA
    # alongside W3R, W4, W3Lb & the roof fascia — AND keeps the workbench flush at windowsill height all the way to W4!
    INSET_R2 = WALL_WS_T + 0.05
    r2_orig = W3_b + eB * INSET_R2 + eA_in * INSET_R2 + Vector((0.0, 0.0, 0.06))
    M_r2 = make_basis(r2_orig, eB, eA_in, eZ)
    R2_L = L_ws - 2.0 * INSET_R2
    R2_D = D_ws - 2.0 * INSET_R2

    def r2_ceil_z(x_loc, y_loc, margin=0.07):
        wpt = M_r2 @ Vector((x_loc, y_loc, 0.0))
        return ws_roof_z(wpt, margin=margin) - wpt.z

    # Wide-plank workshop timber floor
    mb_int.add_box(0.0, R2_L, 0.0, R2_D, -0.05, 0.0, M_r2, mat_id=0.18, ao=0.58, room_id=0.8, rough_tag=0.76, uv_scale=1.1)
    # Back stone wall of workshop (exact sloped top clamped 0.08m under workshop roof!)
    bw0 = M_r2 @ Vector((0.0,  R2_D - 0.04, r2_ceil_z(0.0,  R2_D, 0.08)))
    bw1 = M_r2 @ Vector((R2_L, R2_D - 0.04, r2_ceil_z(R2_L, R2_D, 0.08)))
    bw2 = M_r2 @ Vector((R2_L, R2_D - 0.04, 0.0))
    bw3 = M_r2 @ Vector((0.0,  R2_D - 0.04, 0.0))
    mb_int.add_quad_prism(bw0, bw1, bw2, bw3, uA_in * 0.06, mat_id=0.05, ao=0.72, room_id=0.8, rough_tag=0.88, uv_scale=0.60)
    # Open dark-timber doorway frame in the back stone wall connecting porch -> main cottage!
    mb_int.add_box(0.28, 0.40, R2_D - 0.10, R2_D - 0.02, 0.0, 1.88, M_r2, mat_id=0.15, ao=0.62, room_id=0.8)
    mb_int.add_box(1.12, 1.24, R2_D - 0.10, R2_D - 0.02, 0.0, 1.88, M_r2, mat_id=0.15, ao=0.62, room_id=0.8)
    mb_int.add_box(0.26, 1.26, R2_D - 0.10, R2_D - 0.02, 1.84, 1.96, M_r2, mat_id=0.15, ao=0.65, room_id=0.8)
    # Right inner timber end wall (sloped cleanly under workshop roof!)
    rw0 = M_r2 @ Vector((R2_L - 0.04, 0.0,  r2_ceil_z(R2_L, 0.0,  0.08)))
    rw1 = M_r2 @ Vector((R2_L - 0.04, R2_D, r2_ceil_z(R2_L, R2_D, 0.08)))
    rw2 = M_r2 @ Vector((R2_L - 0.04, R2_D, 0.0))
    rw3 = M_r2 @ Vector((R2_L - 0.04, 0.0,  0.0))
    mb_int.add_quad_prism(rw0, rw1, rw2, rw3, uB_h * 0.04, mat_id=0.15, ao=0.68, room_id=0.8, rough_tag=0.78)
    # Lower timber wainscoting below W3R & W4 + W3Lb
    mb_int.add_box(0.0, R2_L, 0.0, 0.04, 0.0, 0.80, M_r2, mat_id=0.15, ao=0.62, room_id=0.8, rough_tag=0.78)
    mb_int.add_box(0.0, 0.04, 0.0, R2_D, 0.0, 0.80, M_r2, mat_id=0.15, ao=0.60, room_id=0.8, rough_tag=0.78)
    # Interior corner structural timber post (x=0, y=0) & intermediate wall pier (clamped under roof!)
    mb_int.add_box(0.0, 0.10, 0.0, 0.10, 0.0, r2_ceil_z(0.05, 0.05, 0.09), M_r2, mat_id=0.15, ao=0.65, room_id=0.8)
    mb_int.add_box(2.32, 2.48, 0.0, 0.10, 0.0, r2_ceil_z(2.40, 0.05, 0.09), M_r2, mat_id=0.15, ao=0.68, room_id=0.8)

    # Sloped Exposed Timber Rafters + Corrugated Roof Underside clamped strictly BELOW ws_roof_z!
    n_rafters = 9
    for ri in range(n_rafters):
        rx = 0.10 + ri * ((R2_L - 0.20) / (n_rafters - 1))
        p_f = M_r2 @ Vector((rx, 0.02,        r2_ceil_z(rx, 0.02,        0.09)))
        p_b = M_r2 @ Vector((rx, R2_D - 0.04, r2_ceil_z(rx, R2_D - 0.04, 0.09)))
        r_side = uB_h * 0.052
        r_dn = Vector((0, 0, -0.10))
        mb_int.add_quad_prism(p_f - r_side*0.5, p_f + r_side*0.5, p_b + r_side*0.5, p_b - r_side*0.5, r_dn, mat_id=0.15, ao=0.68, room_id=0.8, rough_tag=0.76)
    # Sloped corrugated metal ceiling underside directly above rafters (still 0.05m strictly below exterior roof!)
    c0 = M_r2 @ Vector((0.02,        0.02,        r2_ceil_z(0.02,        0.02,        0.07)))
    c1 = M_r2 @ Vector((R2_L - 0.02, 0.02,        r2_ceil_z(R2_L - 0.02, 0.02,        0.07)))
    c2 = M_r2 @ Vector((R2_L - 0.02, R2_D - 0.04, r2_ceil_z(R2_L - 0.02, R2_D - 0.04, 0.07)))
    c3 = M_r2 @ Vector((0.02,        R2_D - 0.04, r2_ceil_z(0.02,        R2_D - 0.04, 0.07)))
    mb_int.add_quad_prism(c0, c1, c2, c3, Vector((0, 0, -0.025)), mat_id=0.35, ao=0.65, room_id=0.8, rough_tag=0.45, uv_scale=1.4)

    # --- PORCH ENTRYWAY PENDANT LAMP (offset right of W2 transom so bare bulb sits behind solid wall, casting warm diffused glow!) ---
    w2_ctr_w = 0.25 * sum((Vector(c) for c in w2["corners_w"]), Vector((0,0,0)))
    w2_in_dir = -Vector(w2["n_wall"])  # inward from W2 into the porch/entryway
    w2_right  = Vector(w2["u_wall"])   # right along ws_FL wall (toward W3La/W3Lb)
    porch_lamp_pos = w2_ctr_w + w2_in_dir * 0.56 + w2_right * 0.44 + Vector((0.0, 0.0, -0.02))
    # Clamp cleanly below sloped porch roof
    porch_lamp_pos.z = min(porch_lamp_pos.z, ws_roof_z(porch_lamp_pos, margin=0.22))
    M_pl = make_basis(porch_lamp_pos, uB_h, uA_in, eZ)
    cord_h = max(0.08, ws_roof_z(porch_lamp_pos, margin=0.09) - (porch_lamp_pos.z + 0.12))
    mb_int.add_cyl(Vector((0, 0, 0.12 + 0.5 * cord_h)), 0.008, 0.008, cord_h, 8, M_pl, mat_id=0.28, ao=0.80, room_id=0.35)
    # Conical dark-green/slate vintage enamel lampshade + reflective white inner liner!
    mb_int.add_lathe(Vector((0, 0, 0.0)), [(0.155, -0.02), (0.115, 0.04), (0.048, 0.09), (0.030, 0.13)], 28, M_pl, mat_id=0.28, ao=0.90, room_id=0.35, rough_tag=0.32)
    mb_int.add_lathe(Vector((0, 0, -0.004)), [(0.145, -0.018), (0.105, 0.036), (0.042, 0.084)], 24, M_pl, mat_id=0.62, ao=0.98, room_id=0.35, rough_tag=0.22)
    # Glowing warm Edison tungsten bulb right underneath shade!
    mb_int.add_lathe(Vector((0, 0, -0.075)), [(0.008, 0.0), (0.028, 0.014), (0.036, 0.032), (0.034, 0.056), (0.018, 0.085)], 24, M_pl, mat_id=0.92, ao=1.0, room_id=0.35, rough_tag=0.10)

    # Keep porch & workshop open and physically continuous (NO opaque wall blocking W2 from W3La/W3Lb!)
    w2_loc_r2 = M_r2.inverted() @ w2_ctr_w
    py_scr = min(R2_D - 0.18, max(0.95, float(w2_loc_r2.y) - 0.18))
    # Back-wall timber coat rail beside inner cottage door
    mb_int.add_box(1.30, 1.95, R2_D - 0.08, R2_D - 0.04, 1.46, 1.54, M_r2, mat_id=0.18, ao=0.80, room_id=0.35)

    # --- CONTINUOUS L-SHAPED SCARRED TIMBER WORKBENCH (hugging W3Lb -> W3R -> W4 at exact windowsill level!) ---
    wb_z = 0.78  # flush at W3Lb, W3R & W4 windowsill height along the entire vpB-aligned workshop!
    # Main front-right bench along W3R & W4 (x = 0.04 .. R2_L - 0.06, y = 0.02 .. 0.66)
    mb_int.add_box(0.04, R2_L - 0.06, 0.02, 0.66, wb_z - 0.05, wb_z, M_r2, mat_id=0.18, ao=0.86, room_id=0.8, rough_tag=0.68, bevel=0.008)
    # Lower storage shelf under workbench
    mb_int.add_box(0.08, R2_L - 0.10, 0.08, 0.60, 0.22, 0.26, M_r2, mat_id=0.18, ao=0.58, room_id=0.8, rough_tag=0.76)
    # Heavy bench legs
    for lx in (0.10, 1.25, 2.40, 3.55, R2_L - 0.12):
        for ly in (0.08, 0.58):
            mb_int.add_box(lx - 0.04, lx + 0.04, ly - 0.04, ly + 0.04, 0.0, wb_z - 0.05, M_r2, mat_id=0.15, ao=0.56, room_id=0.8)
    # Return wing along W3Lb (x = 0.04 .. 0.66, y = 0.66 .. 1.48)
    mb_int.add_box(0.04, 0.66, 0.66, 1.48, wb_z - 0.05, wb_z, M_r2, mat_id=0.18, ao=0.84, room_id=0.8, rough_tag=0.68, bevel=0.008)
    mb_int.add_box(0.08, 0.60, 1.38, 1.46, 0.0, wb_z - 0.05, M_r2, mat_id=0.15, ao=0.58, room_id=0.8)

    # --- ARCHITECTURAL BACK-WALL SHELF, SKIRTING, BRACKETS, CRATE, LEANING PLANKS & HUNG HAND SAW! ---
    # Heavy weathered dark-oak skirting baseboard running along back & right walls (anchors wall cleanly to plank floor!)
    mb_int.add_box(1.24, R2_L - 0.04, R2_D - 0.08, R2_D - 0.04, 0.0, 0.16, M_r2, mat_id=0.15, ao=0.44, room_id=0.8, rough_tag=0.80)
    mb_int.add_box(R2_L - 0.08, R2_L - 0.04, 0.04, R2_D - 0.04, 0.0, 0.16, M_r2, mat_id=0.15, ao=0.44, room_id=0.8, rough_tag=0.80)
    # Dark weathered wooden tool pegboard & high storage shelf
    mb_int.add_box(1.55, 4.18, R2_D - 0.10, R2_D - 0.05, 0.92, 1.66, M_r2, mat_id=0.15, ao=0.72, room_id=0.8)
    mb_int.add_box(1.55, 4.18, R2_D - 0.34, R2_D - 0.05, 1.62, 1.67, M_r2, mat_id=0.18, ao=0.80, room_id=0.8) # high wall shelf
    # Vertical timber wall battens & sturdy shelf support corbels/brackets (breaks up lower wall & grounds pegboard!)
    for bx in (1.64, 2.48, 3.34, 4.10):
        mb_int.add_box(bx - 0.032, bx + 0.032, R2_D - 0.11, R2_D - 0.04, 0.16, 0.92, M_r2, mat_id=0.15, ao=0.58, room_id=0.8)
        mb_int.add_box(bx - 0.026, bx + 0.026, R2_D - 0.31, R2_D - 0.09, 1.46, 1.62, M_r2, mat_id=0.15, ao=0.64, room_id=0.8)
    # Lower wooden tool rail & hanging pegs just below pegboard + vintage hung hand saw & chisels!
    mb_int.add_box(1.55, 4.18, R2_D - 0.12, R2_D - 0.08, 0.84, 0.92, M_r2, mat_id=0.18, ao=0.74, room_id=0.8)
    for px in (1.78, 2.08, 2.36, 2.64, 2.96, 3.28, 3.52, 3.84):
        mb_int.add_cyl(Vector((0.0, 0.0, 0.0)), 0.008, 0.008, 0.055, 8,
                       M_r2 @ Matrix.Translation((px, R2_D - 0.135, 0.88)) @ Matrix.Rotation(math.radians(90), 4, "X"),
                       mat_id=0.28, ao=0.70, room_id=0.8)
    # Hung vintage steel hand saw (handle + tapered steel blade hanging vertically on pegboard at x=2.96!)
    mb_int.add_box(2.91, 3.01, R2_D - 0.135, R2_D - 0.115, 1.30, 1.42, M_r2, mat_id=0.18, ao=0.78, room_id=0.8) # wooden handle
    mb_int.add_box(2.92, 2.99, R2_D - 0.128, R2_D - 0.122, 0.78, 1.30, M_r2, mat_id=0.75, ao=0.82, room_id=0.8, rough_tag=0.40) # steel blade
    # Slatted wooden floor storage crate tucked right against the lower back wall (x=2.48..3.02, z=0..0.34!)
    mb_int.add_box(2.48, 3.02, R2_D - 0.42, R2_D - 0.08, 0.00, 0.04, M_r2, mat_id=0.18, ao=0.45, room_id=0.8)
    mb_int.add_box(2.48, 3.02, R2_D - 0.42, R2_D - 0.08, 0.30, 0.34, M_r2, mat_id=0.18, ao=0.68, room_id=0.8)
    for cx_s in (2.48, 2.98):
        mb_int.add_box(cx_s, cx_s + 0.04, R2_D - 0.42, R2_D - 0.08, 0.04, 0.30, M_r2, mat_id=0.15, ao=0.55, room_id=0.8)
    for cz_s in (0.06, 0.14, 0.22):
        mb_int.add_box(2.48, 3.02, R2_D - 0.43, R2_D - 0.40, cz_s, cz_s + 0.055, M_r2, mat_id=0.18, ao=0.62, room_id=0.8)
    # Two weathered spare timber planks leaning naturally against the right-side back wall (x=3.86..4.34)!
    for pi_l, (lx0, lw, lh, tilt_d) in enumerate([(3.88, 0.16, 1.05, 0.14), (4.08, 0.19, 0.88, 0.12)]):
        p0 = M_r2 @ Vector((lx0,      R2_D - 0.08 - tilt_d, 0.0))
        p1 = M_r2 @ Vector((lx0 + lw, R2_D - 0.08 - tilt_d, 0.0))
        p2 = M_r2 @ Vector((lx0 + lw, R2_D - 0.08,          lh))
        p3 = M_r2 @ Vector((lx0,      R2_D - 0.08,          lh))
        mb_int.add_quad_prism(p0, p1, p2, p3, (-eA_in) * 0.028, mat_id=0.18 if pi_l == 0 else 0.15, ao=0.64, room_id=0.8, rough_tag=0.78)

    # Hanging Industrial Shaded Workshop Task Lamp (over W3R workbench — primary warm light!)
    ws_lamp_pos = M_r2 @ Vector((1.72, 0.62, 1.46))
    M_wl = make_basis(ws_lamp_pos, uB_h, uA_in, eZ)
    ws_cord_h = max(0.08, ws_roof_z(ws_lamp_pos, margin=0.09) - (ws_lamp_pos.z + 0.14))
    mb_int.add_cyl(Vector((0, 0, 0.14 + 0.5 * ws_cord_h)), 0.008, 0.008, ws_cord_h, 8, M_wl, mat_id=0.28, ao=0.80, room_id=0.8)
    mb_int.add_lathe(Vector((0, 0, 0.0)), [(0.19, -0.02), (0.14, 0.05), (0.055, 0.11), (0.032, 0.15)], 28, M_wl, mat_id=0.75, ao=0.92, room_id=0.8, rough_tag=0.36)
    mb_int.add_lathe(Vector((0, 0, -0.004)), [(0.18, -0.018), (0.13, 0.046), (0.048, 0.104)], 24, M_wl, mat_id=0.62, ao=0.98, room_id=0.8, rough_tag=0.22)
    mb_int.add_lathe(Vector((0, 0, -0.08)), [(0.010, 0.0), (0.032, 0.016), (0.040, 0.034), (0.036, 0.060), (0.018, 0.09)], 24, M_wl, mat_id=0.92, ao=1.0, room_id=0.8, rough_tag=0.10)

    # Secondary Compact Vintage Enamel Task Lamp over W4 right potting bench (soft warm light so W4 is never a dead black void!)
    ws_right_pos = M_r2 @ Vector((3.56, 0.60, 1.46))
    M_wr = make_basis(ws_right_pos, uB_h, uA_in, eZ)
    wr_cord_h = max(0.08, ws_roof_z(ws_right_pos, margin=0.09) - (ws_right_pos.z + 0.12))
    mb_int.add_cyl(Vector((0, 0, 0.12 + 0.5 * wr_cord_h)), 0.007, 0.007, wr_cord_h, 8, M_wr, mat_id=0.28, ao=0.80, room_id=0.8)
    mb_int.add_lathe(Vector((0, 0, 0.0)), [(0.145, -0.018), (0.105, 0.038), (0.044, 0.086), (0.026, 0.12)], 24, M_wr, mat_id=0.28, ao=0.90, room_id=0.8, rough_tag=0.34)
    mb_int.add_lathe(Vector((0, 0, -0.004)), [(0.136, -0.016), (0.098, 0.034), (0.040, 0.080)], 22, M_wr, mat_id=0.62, ao=0.98, room_id=0.8, rough_tag=0.22)
    mb_int.add_lathe(Vector((0, 0, -0.068)), [(0.008, 0.0), (0.026, 0.014), (0.032, 0.030), (0.028, 0.052), (0.014, 0.075)], 20, M_wr, mat_id=0.92, ao=1.0, room_id=0.8, rough_tag=0.10)

    mb_int.export_hmesh(f"{OUT_DIR}/scene03_interior.hmesh")

    # Save exact 3D interior light source positions & room layout frames for real Marso props builder + WebGPU shader!
    hearth_pos = M_r1 @ Vector((0.52, 1.75, 0.45))
    w1_fill_pos = M_r1 @ Vector((w1_x + 0.10, 0.95, 1.55))
    lights_meta = {
        "porch_lamp_w":    [round(float(v), 4) for v in (porch_lamp_pos + Vector((0, 0, -0.06)))],
        "workshop_lamp_w": [round(float(v), 4) for v in (ws_lamp_pos + Vector((0, 0, -0.07)))],
        "workshop_right_w":[round(float(v), 4) for v in (ws_right_pos + Vector((0, 0, -0.06)))],
        "hearth_fire_w":   [round(float(v), 4) for v in hearth_pos],
        "room1_fill_w":    [round(float(v), 4) for v in w1_fill_pos],
        "w2_transom_ctr_w":[round(float(v), 4) for v in w2_ctr_w],
        "w2_n_out":        [round(float(v), 4) for v in Vector(w2["n_wall"])],
        "room1": {
            "M": [[float(M_r1[r][c]) for c in range(4)] for r in range(4)],
            "L": float(R1_L), "D": float(R1_D), "H": float(R1_H),
            "w1_x": float(w1_x), "w1_sill_z": float(w1_sill_z + 0.015),
            "table_x": float(tx), "table_y": float(ty), "table_z": 0.77,
            "dresser_x0": float(dx0), "dresser_x1": float(dx1),
        },
        "room2": {
            "M": [[float(M_r2[r][c]) for c in range(4)] for r in range(4)],
            "L": float(R2_L), "D": float(R2_D), "wb_z": float(wb_z),
            "py_scr": float(py_scr),
        },
    }
    lights_path = f"{OUT_DIR}/cottage_lights.json"
    with open(lights_path, "w") as f:
        json.dump(lights_meta, f, indent=2)
    print(f"Saved cottage interior lights -> {lights_path}")
    print(json.dumps(lights_meta, indent=2))


if __name__ == "__main__":
    main()
