"""
Reusable, kinematic-safe geometric imperfection pass for Blender hard-surface & AnyMachine assets.

Why CAD meshes read as CG even with 2K PBR textures:
  - Ruler-straight sheet-metal edges (0.000 mm bow or hem waviness)
  - Mathematically planar faces (zero oil-canning or freeze-thaw stress warp)
  - Perfectly sharp unbumped exterior corners (zero real impact dings)
  - Perfectly parallel secondary pipes/brackets & identical hex-nut phases

Design rule (kinematic safety):
  Never blindly displace a whole rigged assembly — coaxial hinge pins, sliding rails,
  gasket planes, and precision CNC interiors must stay within engineering tolerances.
  Every displacement field here is smoothly masked to 0.000 mm inside caller-declared
  `protected_zones` (spheres, cylinders, or AABBs) and strictly runs BEFORE `check-strict`
  so swept BVH clash checks mathematically guarantee 0 introduced collisions.

Usage inside any headless Blender build script:
    from harness.lib.geo_imperfections import (
        ImperfectionConfig, ProtectedZone, apply_asset_imperfections
    )
    stats = apply_asset_imperfections(
        sheet_objs=[carcass, hood, door_panel],
        conduit_objs=[conduits],
        protected_zones=[
            ProtectedZone.cylinder((HINGE_X, HINGE_Y, 0.0), (HINGE_X, HINGE_Y, 0.5), r=0.018, fade=0.015),
            ProtectedZone.aabb((-0.17, 0.01, 0.01), (0.17, 0.196, 0.45), fade=0.008),  # interior CNC bay
        ],
        cfg=ImperfectionConfig(seed=42, strength=1.0),
    )
"""

from dataclasses import dataclass, field
import math
import random
from typing import List, Sequence, Tuple
import bpy
import bmesh
from mathutils import Vector, Matrix, noise


@dataclass
class ProtectedZone:
    """Volume where geometric displacement smoothly fades to 0.000 mm."""
    kind: str  # "sphere" | "cylinder" | "aabb"
    p0: Tuple[float, float, float]
    p1: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 0.02
    fade: float = 0.015

    @classmethod
    def sphere(cls, center, radius, fade=0.015):
        return cls("sphere", tuple(center), radius=radius, fade=fade)

    @classmethod
    def cylinder(cls, p0, p1, radius, fade=0.015):
        return cls("cylinder", tuple(p0), tuple(p1), radius=radius, fade=fade)

    @classmethod
    def aabb(cls, bmin, bmax, fade=0.012):
        return cls("aabb", tuple(bmin), tuple(bmax), fade=fade)

    def allow_weight(self, co: Vector) -> float:
        """Return 0.0 strictly inside the protected volume, smoothly ramping to 1.0 across `fade`."""
        if self.kind == "sphere":
            d = (co - Vector(self.p0)).length - self.radius
        elif self.kind == "cylinder":
            a, b = Vector(self.p0), Vector(self.p1)
            ab = b - a
            ab2 = ab.length_squared
            t = 0.0 if ab2 < 1e-12 else max(0.0, min(1.0, (co - a).dot(ab) / ab2))
            closest = a + ab * t
            d = (co - closest).length - self.radius
        elif self.kind == "aabb":
            bmin, bmax = Vector(self.p0), Vector(self.p1)
            dx = max(bmin.x - co.x, 0.0, co.x - bmax.x)
            dy = max(bmin.y - co.y, 0.0, co.y - bmax.y)
            dz = max(bmin.z - co.z, 0.0, co.z - bmax.z)
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
        else:
            return 1.0
        if d <= 0.0:
            return 0.0
        if self.fade <= 1e-6 or d >= self.fade:
            return 1.0
        u = d / self.fade
        return u * u * (3.0 - 2.0 * u)  # C1 smoothstep


@dataclass
class CornerDing:
    """Localized mechanical impact dent with slight volume-preserving rim bulge."""
    center: Tuple[float, float, float]
    direction: Tuple[float, float, float]  # inward push vector (unit)
    radius_m: float = 0.032
    depth_m: float = 0.0024
    rim_bulge: float = 0.16  # slight outward ring lip around dent


@dataclass
class ImperfectionConfig:
    seed: int = 42
    strength: float = 1.0              # global scalar (0.0 = off, 1.0 = subtle real-world, 1.5 = heavily aged)
    max_edge_m: float = 0.020          # adaptive subdivision threshold so straight CAD edges bend smoothly
    bow_amp_m: float = 0.0017          # low-freq thermal/mounting stress bow (1.7 mm)
    edge_wave_amp_m: float = 0.00105   # medium-freq hem/edge ripple along thin sheet metal (1.05 mm)
    micro_dent_amp_m: float = 0.00050  # fine handling dings & pitting across sheet faces (0.50 mm)
    conduit_bend_amp_m: float = 0.0032 # subtle electrician hand-bend asymmetry on external pipes (3.2 mm)
    hardware_wear_amp_m: float = 0.00028  # fine cast/rolled metal pitting & wrench-edge wear on fittings (0.28 mm)
    n_auto_dings: int = 5              # random seeded subtle corner/lip dings
    explicit_dings: List[CornerDing] = field(default_factory=list)


def asymmetric_gravity_gaps(base_gap_m: float, rng: random.Random, strength: float = 1.0) -> Tuple[float, float]:
    """
    Real hinged doors settle downward under gravity: the lower knuckle gap compresses
    tight while the upper gap opens wider. Returns (gap_bottom_m, gap_top_m).
    """
    if strength <= 0.0:
        return base_gap_m, base_gap_m
    bias = rng.uniform(0.55, 0.78) * min(1.3, strength)
    gap_bot = max(0.00018, base_gap_m * (1.0 - bias))
    gap_top = base_gap_m * (1.0 + bias * 1.15) + rng.uniform(0.0, 0.00035) * strength
    return gap_bot, gap_top


def random_fastener_yaw(rng: random.Random) -> float:
    """Random hex-nut tightening phase in [0, 2*pi) so stacked locknuts never line up like CAD."""
    return rng.uniform(0.0, 2.0 * math.pi)


def _combined_mask(co: Vector, zones: Sequence[ProtectedZone]) -> float:
    w = 1.0
    for z in zones:
        w *= z.allow_weight(co)
        if w <= 1e-6:
            return 0.0
    return w


def _subdivide_long_edges(bm: bmesh.types.BMesh, max_edge_m: float, max_passes: int = 4):
    """Adaptively split edges longer than `max_edge_m` while keeping clean quad/grid topology."""
    for _ in range(max_passes):
        long_edges = [e for e in bm.edges if e.calc_length() > max_edge_m]
        if not long_edges:
            break
        bmesh.ops.subdivide_edges(
            bm,
            edges=long_edges,
            cuts=1,
            use_grid_fill=True,
            smooth=0.0,
        )


def _sample_auto_dings(objs, zones: Sequence[ProtectedZone], n_dings: int, rng: random.Random, strength: float) -> List[CornerDing]:
    """Pick `n_dings` exposed exterior vertices (outside protected zones) for realistic corner/lip dings."""
    candidates = []
    for obj in objs:
        me = obj.data
        mw = obj.matrix_world
        for v in me.vertices:
            co = mw @ v.co
            if _combined_mask(co, zones) > 0.85:
                # Prefer exposed outer surfaces (higher radius from bbox center or near top/bottom outer edges)
                candidates.append((co, (mw.to_3x3() @ v.normal).normalized()))
    if not candidates or n_dings <= 0:
        return []
    rng.shuffle(candidates)
    dings = []
    min_sep = 0.085
    for co, nrm in candidates:
        if all((co - Vector(d.center)).length > min_sep for d in dings):
            dings.append(CornerDing(
                center=tuple(co),
                direction=tuple(-nrm),  # push gently inward along surface normal
                radius_m=rng.uniform(0.022, 0.044),
                depth_m=rng.uniform(0.0012, 0.0026) * strength,
                rim_bulge=rng.uniform(0.10, 0.20),
            ))
            if len(dings) >= n_dings:
                break
    return dings


def _eval_ding(co: Vector, d: CornerDing) -> Vector:
    dist = (co - Vector(d.center)).length
    if dist >= d.radius_m * 1.65:
        return Vector((0.0, 0.0, 0.0))
    r = dist / max(d.radius_m, 1e-5)
    # Mexican-hat style smooth indentation with subtle volume-preserving rim around r~1.1
    core = math.exp(-2.2 * r * r)
    rim = -d.rim_bulge * math.exp(-4.5 * (r - 1.05) ** 2)
    return Vector(d.direction) * (d.depth_m * (core + rim))


def apply_sheet_metal_imperfection(
    obj: bpy.types.Object,
    protected_zones: Sequence[ProtectedZone],
    dings: Sequence[CornerDing],
    cfg: ImperfectionConfig,
    seed_offset: Vector,
) -> dict:
    """Deform thin-gauge sheet-metal mesh with smooth stress bow, hem wave & localized dings."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    _subdivide_long_edges(bm, cfg.max_edge_m)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    mw = obj.matrix_world
    mw_inv = mw.inverted()
    mw3 = mw.to_3x3()

    disps = []
    locked = 0
    s = cfg.strength

    for v in bm.verts:
        wco = mw @ v.co
        w = _combined_mask(wco, protected_zones)
        if w <= 1e-5:
            locked += 1
            continue
        wnrm = (mw3 @ v.normal).normalized()

        # 1. Low-frequency continuous 3D stress bow (shared world field -> adjacent faces move coherently!)
        p_low = wco * 3.4 + seed_offset
        bow = noise.noise_vector(p_low) * (cfg.bow_amp_m * s)

        # 2. Medium-frequency thin-gauge hem/panel wave (along surface normal so wall thickness stays intact!)
        p_med = wco * 11.5 + seed_offset * 1.7
        wave_scalar = noise.noise(p_med) * (cfg.edge_wave_amp_m * s)

        # 3. Fine surface handling micro-undulation
        p_fine = wco * 28.0 + seed_offset * 2.3
        fine_scalar = noise.noise(p_fine) * (cfg.micro_dent_amp_m * s)

        # Keep displacement primarily coherent so opposite faces of a 2 mm sheet move together (no pinching!)
        # Using world-space vector field for bow + small normal component attenuated cleanly
        delta = bow + Vector((
            noise.noise(p_med + Vector((1.3, 0.0, 0.0))),
            noise.noise(p_med + Vector((0.0, 2.7, 0.0))),
            noise.noise(p_med + Vector((0.0, 0.0, 4.1))),
        )) * (cfg.edge_wave_amp_m * s * 0.75) + wnrm * (fine_scalar * 0.65 + wave_scalar * 0.35)

        for d in dings:
            delta += _eval_ding(wco, d)

        delta *= w
        v.co = mw_inv @ (wco + delta)
        disps.append(delta.length * 1000.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    disps.sort()
    n = len(disps)
    return {
        "object": obj.name,
        "verts_total": n + locked,
        "verts_locked": locked,
        "max_disp_mm": round(disps[-1], 3) if n else 0.0,
        "p95_disp_mm": round(disps[int(0.95 * (n - 1))], 3) if n else 0.0,
    }


def apply_conduit_imperfection(
    obj: bpy.types.Object,
    protected_zones: Sequence[ProtectedZone],
    cfg: ImperfectionConfig,
    seed_offset: Vector,
) -> dict:
    """Apply subtle asymmetric electrician hand-bend drift to external EMT pipes & mounts (glands locked!)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    mw = obj.matrix_world
    mw_inv = mw.inverted()
    disps = []
    locked = 0
    s = cfg.strength

    for v in bm.verts:
        wco = mw @ v.co
        w = _combined_mask(wco, protected_zones)
        if w <= 1e-5:
            locked += 1
            continue
        # Smooth low-frequency bend drift so circular tube cross-sections stay circular (zero squashing!)
        p = wco * 2.2 + seed_offset * 3.1
        delta = noise.noise_vector(p) * (cfg.conduit_bend_amp_m * s) * w
        v.co = mw_inv @ (wco + delta)
        disps.append(delta.length * 1000.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    disps.sort()
    n = len(disps)
    return {
        "object": obj.name,
        "verts_total": n + locked,
        "verts_locked": locked,
        "max_disp_mm": round(disps[-1], 3) if n else 0.0,
        "p95_disp_mm": round(disps[int(0.95 * (n - 1))], 3) if n else 0.0,
    }


def apply_hardware_wear(
    obj: bpy.types.Object,
    protected_zones: Sequence[ProtectedZone],
    cfg: ImperfectionConfig,
    seed_offset: Vector,
    max_edge_m: float = 0.008,
) -> dict:
    """
    Subtle high-frequency cast/rolled metal surface wear & wrench-edge roughness on exterior
    hardware (hinge barrels, hex locknuts, conduit couplings, rubber grommets) while respecting
    protected kinematic bores/axes.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    _subdivide_long_edges(bm, max_edge_m, max_passes=2)
    bm.verts.ensure_lookup_table()
    bm.normal_update()

    mw = obj.matrix_world
    mw_inv = mw.inverted()
    mw3 = mw.to_3x3()

    disps = []
    locked = 0
    amp = cfg.hardware_wear_amp_m * cfg.strength

    for v in bm.verts:
        wco = mw @ v.co
        w = _combined_mask(wco, protected_zones)
        if w <= 1e-5:
            locked += 1
            continue
        wnrm = (mw3 @ v.normal).normalized()
        # Multi-frequency fine metal casting roughness + subtle edge ding
        n1 = noise.noise(wco * 95.0 + seed_offset * 4.1)
        n2 = noise.noise(wco * 240.0 + seed_offset * 5.7)
        # Occasional sharper wrench-flat nick where noise exceeds threshold
        nick = -1.6 * max(0.0, n1 - 0.35)
        delta = wnrm * ((0.55 * n1 + 0.30 * n2 + nick) * amp * w)
        v.co = mw_inv @ (wco + delta)
        disps.append(delta.length * 1000.0)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    disps.sort()
    n = len(disps)
    return {
        "object": obj.name,
        "verts_total": n + locked,
        "verts_locked": locked,
        "max_disp_mm": round(disps[-1], 3) if n else 0.0,
        "p95_disp_mm": round(disps[int(0.95 * (n - 1))], 3) if n else 0.0,
    }


def apply_asset_imperfections(
    sheet_objs: Sequence[bpy.types.Object],
    conduit_objs: Sequence[bpy.types.Object] = (),
    hardware_objs: Sequence[bpy.types.Object] = (),
    protected_zones: Sequence[ProtectedZone] = (),
    hardware_protected_zones: Sequence[ProtectedZone] = (),
    cfg: ImperfectionConfig = None,
) -> dict:
    """
    Main harness entry point: apply kinematic-safe real-world geometric imperfections to an asset.
    Deterministic for a given `cfg.seed`. Returns quantitative audit stats for `*_info.json`.
    """
    if cfg is None:
        cfg = ImperfectionConfig()
    if cfg.strength <= 0.0:
        return {"enabled": False}

    rng = random.Random(cfg.seed)
    seed_offset = Vector((rng.uniform(-50, 50), rng.uniform(-50, 50), rng.uniform(-50, 50)))

    dings = list(cfg.explicit_dings) + _sample_auto_dings(sheet_objs, protected_zones, cfg.n_auto_dings, rng, cfg.strength)

    obj_reports = []
    for o in sheet_objs:
        obj_reports.append(apply_sheet_metal_imperfection(o, protected_zones, dings, cfg, seed_offset))
    for o in conduit_objs:
        obj_reports.append(apply_conduit_imperfection(o, protected_zones, cfg, seed_offset))
    for o in hardware_objs:
        obj_reports.append(apply_hardware_wear(o, hardware_protected_zones, cfg, seed_offset))

    mount_skew_deg = {
        "roll_deg": round(rng.uniform(-0.85, 0.85) * cfg.strength, 3),
        "pitch_deg": round(rng.uniform(-0.45, 0.45) * cfg.strength, 3),
        "yaw_deg": round(rng.uniform(-0.65, 0.65) * cfg.strength, 3),
    }

    report = {
        "enabled": True,
        "seed": cfg.seed,
        "strength": cfg.strength,
        "dings_count": len(dings),
        "mount_skew_deg": mount_skew_deg,
        "objects": obj_reports,
    }
    return report
