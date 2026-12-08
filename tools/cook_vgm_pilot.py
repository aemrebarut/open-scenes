from pathlib import Path
#!/usr/bin/env python3
"""
Offline scan cooker for Scene 03 Step-2 Virtualized Geometry A/B Pilot.
Takes scenes/03-forest-house/quixel_refs/firewood_quixel/tiukbj3qx_tier_0.gltf
(1,074,254 triangles, 1 opaque doubleSided PBR material) and produces:
  1. pilot_scan.vmesh2 -> compiled via tools/vgm-builder/vgm-builder into pilot_scan.vgm
  2. pilot_ref_lod0.hmesh (full 1,074,254-tri exact indexed reference)
  3. pilot_lod0.hmesh (~64K tris), pilot_lod1.hmesh (~16K tris), pilot_lod2.hmesh (~4K tris)
     (fair Blender QEM discrete indexed LOD baseline)
  4. pilot_shadow_proxy.hmesh (~1.5K tris fixed coarse shadow caster for near cascade)
  5. Shared 2048x2048 PBR maps: pilot_alb.jpg, pilot_nrm.jpg, pilot_orm.jpg
     (identical across ref / discrete LOD / VGM modes so textures never confound geometry A/B)
"""

import json
import os
import struct
import subprocess
import tempfile
import numpy as np
from PIL import Image

ROOT = str(Path(__file__).resolve().parents[1])
SRC_DIR = f"{ROOT}/scenes/03-forest-house/quixel_refs/firewood_quixel"
OUT_DIR = f"{ROOT}/scenes/03-forest-house/terrain/vgm_pilot"
VGM_BUILDER = f"{ROOT}/tools/vgm-builder/vgm-builder"
BLENDER = __import__("os").environ.get("BLENDER_BIN", "blender")


def load_gltf_mesh():
    with open(f"{SRC_DIR}/tiukbj3qx_tier_0.gltf") as f:
        g = json.load(f)
    with open(f"{SRC_DIR}/tiukbj3qx_tier_0.bin", "rb") as f:
        buf = f.read()

    def read_acc(idx):
        acc = g["accessors"][idx]
        bv = g["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        dt = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[acc["componentType"]]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        arr = np.frombuffer(buf, dtype=dt, count=acc["count"] * ncomp, offset=off)
        return arr.reshape(acc["count"], ncomp).copy() if ncomp > 1 else arr.copy()

    # Apply glTF scale=0.01 (cm->m); node +90 deg X maps Z-up->glTF Y-up, so Scene 03 Z-up cancels it cleanly.
    pos = read_acc(0).astype(np.float32) * 0.01
    nrm = read_acc(1).astype(np.float32)
    uv = read_acc(2).astype(np.float32)
    idx = read_acc(4).astype(np.uint32).reshape(-1, 3)

    # Normalize normals & seat resting cleanly at z=0 centered in XY
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(nlen > 1e-8, nrm / np.maximum(nlen, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    cx = 0.5 * (pos[:, 0].min() + pos[:, 0].max())
    cy = 0.5 * (pos[:, 1].min() + pos[:, 1].max())
    z0 = pos[:, 2].min()
    pos[:, 0] -= cx
    pos[:, 1] -= cy
    pos[:, 2] -= z0

    # Verify positive outward signed volume & winding
    p0, p1, p2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vol = float(np.sum(np.einsum("ij,ij->i", p0, fn)) / 6.0)
    align = float(np.mean(np.einsum("ij,ij->i", fn, nrm[idx[:, 0]] + nrm[idx[:, 1]] + nrm[idx[:, 2]]) > 0))
    print(f"[cook] Loaded tiukbj3qx_tier_0: {len(pos):,} verts, {len(idx):,} tris, vol={vol:.6f} m^3, nrm_align={align*100:.2f}%")
    print(f"[cook] Seated Z-up meters AABB: min={pos.min(0).round(4)} max={pos.max(0).round(4)}")
    return pos, nrm, uv, idx


def write_hmesh(path, pos, nrm, uv, idx):
    nv, nt = len(pos), len(idx)
    # Standard 12-float Scene 03 HMSH v1 layout: pos(3), nrm(3), uv(2), vcol(4)
    # Match firewood_fs vcol convention: r=bark/wood age(0.5), g=end-cut/weather(0.5), b=ao(1.0), a=log_id(0.35)
    verts = np.empty((nv, 12), dtype="<f4")
    verts[:, 0:3] = pos
    verts[:, 3:6] = nrm
    verts[:, 6:8] = uv
    # Gentle vertical contact AO ramp on base [0..0.04m]
    ao_z = 0.78 + 0.22 * np.clip(pos[:, 2] / 0.04, 0.0, 1.0)
    verts[:, 8] = 0.50
    verts[:, 9] = 0.50
    verts[:, 10] = ao_z
    verts[:, 11] = 0.35

    with open(path, "wb") as f:
        f.write(struct.pack("<4sIII", b"HMSH", 1, nv, nt))
        f.write(verts.tobytes())
        f.write(np.ascontiguousarray(idx, dtype="<u4").tobytes())
    print(f"[cook] Wrote {os.path.basename(path):26s}: {nv:7,d} verts, {nt:9,d} tris ({os.path.getsize(path)/1e6:6.2f} MB)")


def write_vmesh2(path, pos, nrm, uv, idx):
    nv, nt = len(pos), len(idx)
    cavity = np.clip(0.78 + 0.22 * np.clip(pos[:, 2] / 0.04, 0.0, 1.0), 0.08, 0.98).astype("<f4")
    with open(path, "wb") as f:
        # Magic "VMS2", flags=1 (hasUvs), nv, nt
        f.write(struct.pack("<4sIII", b"VMS2", 1, nv, nt))
        f.write(np.ascontiguousarray(pos, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(nrm, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(uv, dtype="<f4").tobytes())
        f.write(cavity.tobytes())
        f.write(np.ascontiguousarray(idx, dtype="<u4").tobytes())
    print(f"[cook] Wrote {os.path.basename(path):26s}: {nv:7,d} verts, {nt:9,d} tris ({os.path.getsize(path)/1e6:6.2f} MB)")


def cook_shared_textures():
    tex_in = f"{SRC_DIR}/Textures"
    jobs = [
        ("T_tiukbj3qx_4K_B.png", "pilot_alb.jpg", 93),
        ("T_tiukbj3qx_4K_N.png", "pilot_nrm.jpg", 94),
        ("T_tiukbj3qx_4K_ORM.png", "pilot_orm.jpg", 92),
    ]
    for src_name, dst_name, q in jobs:
        dst = f"{OUT_DIR}/{dst_name}"
        img = Image.open(f"{tex_in}/{src_name}").convert("RGB")
        img2k = img.resize((2048, 2048), Image.Resampling.LANCZOS)
        img2k.save(dst, quality=q, subsampling=0)
        print(f"[cook] Texture {dst_name:16s}: 2048x2048 ({os.path.getsize(dst)/1e6:.2f} MB)")


def build_discrete_lods_blender(ref_hmesh_path):
    """Use Blender's QEM Collapse Decimate modifier (delimit UV seams) for fair discrete indexed LODs + shadow proxy."""
    script = f"""
import bpy, bmesh, struct, os
import numpy as np

ref_path = {ref_hmesh_path!r}
out_dir = {OUT_DIR!r}

with open(ref_path, "rb") as f:
    raw = f.read()
magic, ver, nv, nt = struct.unpack_from("<4sIII", raw, 0)
verts = np.frombuffer(raw, dtype="<f4", count=nv*12, offset=16).reshape(nv, 12)
tris = np.frombuffer(raw, dtype="<u4", count=nt*3, offset=16 + nv*48).reshape(nt, 3)

# Clear scene
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new("pilot_base")
me.vertices.add(nv)
me.vertices.foreach_set("co", verts[:, 0:3].ravel())
me.loops.add(nt * 3)
me.loops.foreach_set("vertex_index", tris.ravel())
me.polygons.add(nt)
me.polygons.foreach_set("loop_start", np.arange(0, nt * 3, 3, dtype=np.int32))
me.polygons.foreach_set("loop_total", np.full(nt, 3, dtype=np.int32))
uv_layer = me.uv_layers.new(name="UVMap")
uv_loops = verts[tris.ravel(), 6:8].copy()
# Blender UV v=1-v for image space isn't needed since we export directly back to WebGPU UV; keep exact (u, v)!
uv_layer.data.foreach_set("uv", uv_loops.ravel())
me.update()

obj = bpy.data.objects.new("pilot_base", me)
bpy.context.collection.objects.link(obj)
bpy.context.view_layer.objects.active = obj

targets = [
    ("pilot_lod0.hmesh", 64000),
    ("pilot_lod1.hmesh", 16000),
    ("pilot_lod2.hmesh", 4000),
    ("pilot_shadow_proxy.hmesh", 1500),
]

for fname, target_tris in targets:
    dup = obj.copy()
    dup.data = obj.data.copy()
    bpy.context.collection.objects.link(dup)
    bpy.context.view_layer.objects.active = dup

    mod = dup.modifiers.new("Dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = max(0.0005, min(1.0, float(target_tris) / float(nt)))
    mod.use_collapse_triangulate = True
    mod.delimit = {{"UV"}}
    bpy.ops.object.modifier_apply(modifier="Dec")

    deps = bpy.context.evaluated_depsgraph_get()
    em = dup.evaluated_get(deps).to_mesh()
    em.calc_loop_triangles()
    em_uv = em.uv_layers.active.data if em.uv_layers.active else None

    v_co = np.empty(len(em.vertices) * 3, dtype=np.float32)
    em.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape(-1, 3)

    v_nrm = np.empty(len(em.vertices) * 3, dtype=np.float32)
    em.vertices.foreach_get("normal", v_nrm)
    v_nrm = v_nrm.reshape(-1, 3)

    lt_n = len(em.loop_triangles)
    lt_loops = np.empty(lt_n * 3, dtype=np.int32)
    lt_verts = np.empty(lt_n * 3, dtype=np.int32)
    em.loop_triangles.foreach_get("loops", lt_loops)
    em.loop_triangles.foreach_get("vertices", lt_verts)

    l_uv = np.empty(len(em.loops) * 2, dtype=np.float32)
    if em_uv is not None:
        em_uv.foreach_get("uv", l_uv)
    else:
        l_uv[:] = 0.0
    l_uv = l_uv.reshape(-1, 2)

    # Exact full-record dedup per loop corner (preserves UV seams cleanly!)
    c_pos = v_co[lt_verts]
    c_nrm = v_nrm[lt_verts]
    c_uv = l_uv[lt_loops]
    ao_z = 0.78 + 0.22 * np.clip(c_pos[:, 2] / 0.04, 0.0, 1.0)
    rec = np.empty((len(lt_verts), 12), dtype="<f4")
    rec[:, 0:3] = c_pos
    rec[:, 3:6] = c_nrm
    rec[:, 6:8] = c_uv
    rec[:, 8] = 0.50
    rec[:, 9] = 0.50
    rec[:, 10] = ao_z
    rec[:, 11] = 0.35

    rview = np.ascontiguousarray(rec).view(np.dtype((np.void, 48))).ravel()
    _, first_i, inv_i = np.unique(rview, return_index=True, return_inverse=True)
    ord_i = np.argsort(first_i)
    remap = np.empty_like(ord_i)
    remap[ord_i] = np.arange(len(ord_i), dtype=np.int64)
    v_out = np.ascontiguousarray(rec[first_i[ord_i]])
    t_out = remap[inv_i].astype("<u4").reshape(lt_n, 3)

    out_p = os.path.join(out_dir, fname)
    with open(out_p, "wb") as f:
        f.write(struct.pack("<4sIII", b"HMSH", 1, len(v_out), lt_n))
        f.write(v_out.tobytes())
        f.write(t_out.tobytes())
    print(f"[blender] Wrote {{fname:26s}}: {{len(v_out):7,d}} verts, {{lt_n:7,d}} tris ({{os.path.getsize(out_p)/1e6:5.2f}} MB)")

    dup.evaluated_get(deps).to_mesh_clear()
    bpy.data.objects.remove(dup, do_unlink=True)
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(script)
        script_path = tf.name
    try:
        res = subprocess.run([BLENDER, "--background", "--python", script_path], check=True, capture_output=True, text=True)
        for line in res.stdout.splitlines():
            if line.startswith("[blender]"):
                print(line)
    finally:
        os.unlink(script_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pos, nrm, uv, idx = load_gltf_mesh()

    ref_hmesh = f"{OUT_DIR}/pilot_ref_lod0.hmesh"
    vmesh2 = f"{OUT_DIR}/pilot_scan.vmesh2"
    vgm_out = f"{OUT_DIR}/pilot_scan.vgm"

    write_hmesh(ref_hmesh, pos, nrm, uv, idx)
    write_vmesh2(vmesh2, pos, nrm, uv, idx)
    cook_shared_textures()

    print("[cook] Compiling VGM3 cluster DAG via vgm-builder...")
    res = subprocess.run([VGM_BUILDER, "--vmesh2", vmesh2, "--out", vgm_out], check=True, capture_output=True, text=True)
    print(res.stdout.strip())

    # Remove large intermediate .vmesh2 once .vgm is built
    os.remove(vmesh2)

    print("[cook] Generating discrete indexed LODs & fixed coarse shadow proxy via Blender QEM...")
    build_discrete_lods_blender(ref_hmesh)

    # Write manifest summarizing exact sizes for the A/B benchmark
    files = {}
    for fn in sorted(os.listdir(OUT_DIR)):
        p = f"{OUT_DIR}/{fn}"
        if os.path.isfile(p):
            files[fn] = os.path.getsize(p)
    manifest = {
        "source": "quixel_refs/firewood_quixel/tiukbj3qx_tier_0.gltf",
        "source_tris": int(len(idx)),
        "source_verts": int(len(pos)),
        "aabb_min": [float(x) for x in pos.min(0)],
        "aabb_max": [float(x) for x in pos.max(0)],
        "files_bytes": files,
    }
    with open(f"{OUT_DIR}/pilot_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[cook] Done! Manifest written to {OUT_DIR}/pilot_manifest.json")


if __name__ == "__main__":
    main()
