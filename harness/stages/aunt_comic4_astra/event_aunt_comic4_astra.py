"""Bake a Comic 4 walk from the repository root with Blender. See run.sh."""
import json, math, struct, sys, subprocess
from pathlib import Path
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capture import gauss
from comic_motion import TAKES
import os
repo=Path.cwd()
work=Path(__file__).resolve().parent
sd=repo/'scenes/01c-dusk-corner'
actor_id=sys.argv[sys.argv.index('--')+1]
assert actor_id in TAKES
out=work/'out'/actor_id
out.mkdir(parents=True,exist_ok=True)
bundle_dir=out
blend_path=sd/'actors/aunt_walker/mpfb/aunt_ready.blend'
bvh_dir=repo/'scratch/aunt_candidates/comic4'
FPS_SIM = FPS_OUT = 24
def smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def quintic(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def catmull_rom(pts, u):
    pts = np.asarray(pts, np.float32)
    n = len(pts) - 1
    t = np.clip(u, 0.0, 1.0) * n
    i = min(int(math.floor(t)), n - 1)
    f = t - i
    p0, p1 = pts[max(0, i - 1)], pts[i]
    p2, p3 = pts[min(n, i + 1)], pts[min(n, i + 2)]
    f2, f3 = f * f, f * f * f
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f3)


def pchip_eval(xs, ys, xq):
    xs = np.asarray(xs, np.float64); ys = np.asarray(ys, np.float64)
    n = len(xs)
    h = np.diff(xs); d = np.diff(ys) / h
    m = np.zeros(n, np.float64)
    for k in range(1, n - 1):
        if d[k - 1] * d[k] > 0:
            w1 = 2 * h[k] + h[k - 1]; w2 = h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0] = ((2 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if m[0] * d[0] <= 0: m[0] = 0.0
    elif abs(m[0]) > 3 * abs(d[0]): m[0] = 3 * d[0]
    m[-1] = ((2 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    if m[-1] * d[-1] <= 0: m[-1] = 0.0
    elif abs(m[-1]) > 3 * abs(d[-1]): m[-1] = 3 * d[-1]

    xq_arr = np.atleast_1d(np.asarray(xq, np.float64))
    out = np.empty_like(xq_arr)
    for idx, xv in enumerate(xq_arr):
        if xv <= xs[0]:
            out[idx] = ys[0] + m[0] * (xv - xs[0])
        elif xv >= xs[-1]:
            out[idx] = ys[-1] + m[-1] * (xv - xs[-1])
        else:
            k = int(np.searchsorted(xs, xv) - 1)
            t = (xv - xs[k]) / h[k]
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            out[idx] = h00 * ys[k] + h10 * h[k] * m[k] + h01 * ys[k + 1] + h11 * h[k] * m[k + 1]
    return float(out[0]) if np.ndim(xq) == 0 else out.astype(np.float32)


bpy.ops.wm.open_mainfile(filepath=str(blend_path))
arm = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]
mesh_obj = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name == "AuntUnified"][0]
bpy.context.view_layer.objects.active = mesh_obj

for mod in mesh_obj.modifiers:
    if mod.type == "ARMATURE":
        mod.use_deform_preserve_volume = True

zs = [v.co.z for v in mesh_obj.data.vertices]
z_min_raw, z_max_raw = min(zs), max(zs)
TARGET_H = 1.62
sc_u = TARGET_H / max(z_max_raw - z_min_raw, 1e-4)
for v in mesh_obj.data.vertices:
    v.co.x *= sc_u; v.co.y *= sc_u; v.co.z = (v.co.z - z_min_raw) * sc_u
mesh_obj.data.update()

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
for eb in arm.data.edit_bones:
    eb.head = Vector((eb.head.x * sc_u, eb.head.y * sc_u, (eb.head.z - z_min_raw) * sc_u))
    eb.tail = Vector((eb.tail.x * sc_u, eb.tail.y * sc_u, (eb.tail.z - z_min_raw) * sc_u))
bpy.ops.object.mode_set(mode="OBJECT")

vg_by_name = {vg.name: vg for vg in mesh_obj.vertex_groups}
n_sole_rig = 0
for s_tag in ("l", "r"):
    vg_foot = vg_by_name.get(f"foot_{s_tag}")
    vg_ball = vg_by_name.get(f"ball_{s_tag}")
    if vg_foot is None:
        continue
    idxs = {vg_foot.index} | ({vg_ball.index} if vg_ball else set())
    sel = [v for v in mesh_obj.data.vertices if sum(g.weight for g in v.groups if g.group in idxs) > 0.45 and v.co.z < 0.048]
    if not sel:
        continue
    z_low = min(v.co.z for v in sel)
    for v in sel:
        if vg_ball is not None:
            w_b = sum(g.weight for g in v.groups if g.group == vg_ball.index)
            if w_b > 0.45:
                continue
        dz = v.co.z - z_low
        t = max(0.0, min(1.0, (dz - 0.012) / 0.024))
        alpha = (1.0 - t * t * (3.0 - 2.0 * t)) * 0.75
        if alpha <= 0.01:
            continue
        old = {g.group: g.weight for g in v.groups}
        for gi, w in old.items():
            if mesh_obj.vertex_groups[gi].name not in arm.data.bones:continue
            nv = w * (1.0 - alpha) + (alpha if gi == vg_foot.index else 0.0)
            if nv > 1e-5:
                mesh_obj.vertex_groups[gi].add([v.index], nv, "REPLACE")
            else:
                mesh_obj.vertex_groups[gi].remove([v.index])
        if vg_foot.index not in old:
            vg_foot.add([v.index], alpha, "REPLACE")
        n_sole_rig += 1
print(f"MPFB2 normalized to {TARGET_H:.2f}m | DQ skinning=ON | rigid boot heel verts={n_sole_rig}", flush=True)

rest_head = {b.name: b.head_local.copy() for b in arm.data.bones}
rest_dir  = {b.name: (b.tail_local - b.head_local).normalized() for b in arm.data.bones}
L_THIGH_L = (rest_head["calf_l"] - rest_head["thigh_l"]).length
L_CALF_L  = (rest_head["foot_l"] - rest_head["calf_l"]).length
L_THIGH_R = (rest_head["calf_r"] - rest_head["thigh_r"]).length
L_CALF_R  = (rest_head["foot_r"] - rest_head["calf_r"]).length
SOLE_Z_OFF = float(0.5 * (rest_head["foot_l"].z + rest_head["foot_r"].z)) - 0.004
HIP_Z_REST = float(0.5 * (rest_head["thigh_l"].z + rest_head["thigh_r"].z))
HIP_HALF_W = float(0.5 * (rest_head["thigh_l"].x - rest_head["thigh_r"].x))


# ------------------------------------------------------------------ 3. True 3D Street Terrain (Pavement -> Road -> Pavement)
M_street = json.loads((sd / "proxy/model/model.json").read_text())
up_g = np.array(M_street["frame"]["up"], np.float32)
g0_plane = float(M_street["frame"]["ground_m"])

def road_y(x, z):
    return float((g0_plane - x * up_g[0] - z * up_g[2]) / up_g[1])

def x_curb_left(z):
    return 4.04 + 0.280 * (z - 30.0)

def x_curb_right(z):
    return 7.85 + 0.328 * (z - 27.3)

def pavement_offset(x, z):
    w_l = 1.0 - float(smoothstep((x - (x_curb_left(z) - 0.06)) / 0.14))
    w_r = float(smoothstep((x - (x_curb_right(z) - 0.06)) / 0.14))
    return 0.125 * w_l + 0.115 * w_r

def ground_y(x, z):
    return road_y(x, z) + pavement_offset(x, z)

def terrain_y_vec(xs, zs):
    base_y = (g0_plane - xs * up_g[0] - zs * up_g[2]) / up_g[1]
    xl = 4.04 + 0.280 * (zs - 30.0); xr = 7.85 + 0.328 * (zs - 27.3)
    tl = np.clip((xs - (xl - 0.06)) / 0.14, 0.0, 1.0)
    tr = np.clip((xs - (xr - 0.06)) / 0.14, 0.0, 1.0)
    return base_y + 0.125 * (1.0 - tl*tl*(3.0 - 2.0*tl)) + 0.115 * (tr*tr*(3.0 - 2.0*tr))

WAYPOINTS_XZ = np.array([
    [+3.28, 32.60],
    [+3.82, 32.02],
    [+4.32, 31.38],
    [+5.05, 30.48],
    [+6.00, 29.40],
    [+7.12, 28.25],
    [+7.96, 27.42],
    [+9.10, 26.85],
    [+10.05, 26.55],
], dtype=np.float32)

N_ARC = 1000
arc_u = np.linspace(0.0, 1.0, N_ARC, dtype=np.float32)
arc_xz = np.array([catmull_rom(WAYPOINTS_XZ, float(u)) for u in arc_u], dtype=np.float32)
arc_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(arc_xz, axis=0), axis=1))])
TOTAL_DIST = float(arc_s[-1])

dl_arc = arc_xz[:, 0] - np.array([x_curb_left(z) for z in arc_xz[:, 1]], dtype=np.float32)
dr_arc = arc_xz[:, 0] - np.array([x_curb_right(z) for z in arc_xz[:, 1]], dtype=np.float32)
S_CURB_L = float(np.interp(0.0, dl_arc, arc_s))
S_CURB_R = float(np.interp(0.0, dr_arc, arc_s))
S_MID_ROAD = 0.5 * (S_CURB_L + S_CURB_R)
print(f"Street: TOTAL={TOTAL_DIST:.3f}m, S_CURB_L={S_CURB_L:.3f}m, S_CURB_R={S_CURB_R:.3f}m, Road={S_CURB_R-S_CURB_L:.3f}m", flush=True)

def path_frame_at_s(s_val):
    s_c = float(np.clip(s_val, 0.0, TOTAL_DIST))
    x = float(np.interp(s_c, arc_s, arc_xz[:, 0]))
    z = float(np.interp(s_c, arc_s, arc_xz[:, 1]))
    s0, s1 = max(0.0, s_c - 0.35), min(TOTAL_DIST, s_c + 0.35)
    tx = float(np.interp(s1, arc_s, arc_xz[:, 0]) - np.interp(s0, arc_s, arc_xz[:, 0]))
    tz = float(np.interp(s1, arc_s, arc_xz[:, 1]) - np.interp(s0, arc_s, arc_xz[:, 1]))
    tn = math.hypot(tx, tz) or 1.0
    tx /= tn; tz /= tn
    if s_val < 0.0:
        x += tx * s_val; z += tz * s_val
    elif s_val > TOTAL_DIST:
        x += tx * (s_val - TOTAL_DIST); z += tz * (s_val - TOTAL_DIST)
    return x, z, tx, tz, tz, -tx


# Give the lower wool panels continuous ipsilateral thigh influence. The stock
# hem follows the pelvis strongly enough for the advancing knee to emerge.
# Rigid boot soles also make a fixed material-point contact measurable.
bone_names = set(rest_head)
for v in mesh_obj.data.vertices:
    groups = {mesh_obj.vertex_groups[g.group].name:g.weight for g in v.groups}
    x,y,z = v.co
    target = None
    if groups.get('layer_coat',0)>.5 and z < .82:
        strength = .38 * smoothstep((.82-z)/.29)
        left = smoothstep((x+.14)/.28)
        target = {'thigh_l':left, 'thigh_r':1-left}
    if groups.get('layer_boots',0)>.5 and z < .135:
        strength = smoothstep((.135-z)/.052)
        target = {'foot_l' if x>0 else 'foot_r':1.}
    if groups.get('layer_scarf',0)>.5 and z<1.43:
        # Give the scarf a continuous falloff across the clavicle/neck seam.
        neck=float(smoothstep((z-1.29)/.14))
        target={'spine_03':1-neck,'neck_01':neck}
        strength=.90*smoothstep((1.43-z)/.045)
    if target is not None:
        for bn in (set(groups)&bone_names) | set(target):
            w = groups.get(bn,0)*(1-strength)+strength*target.get(bn,0.)
            mesh_obj.vertex_groups[bn].add([v.index],float(w),'REPLACE')

if actor_id=='aunt_walker_kling_curbs':
    for v in mesh_obj.data.vertices:
        groups={mesh_obj.vertex_groups[g.group].name:g.weight for g in v.groups}
        x,y,z=v.co
        if max(groups.get('layer_coat',0),groups.get('layer_pants',0))<.5:continue
        w=.72*smoothstep((z-.60)/.12)*smoothstep((.99-z)/.13)*smoothstep((.32-abs(x))/.085)
        if w<=0:continue
        mix=smoothstep((x+.10)/.20);thigh=1-smoothstep((z-.63)/.30)
        smooth_weights={'pelvis':1-thigh,'thigh_l':thigh*mix,'thigh_r':thigh*(1-mix)}
        for bn in (set(groups)&bone_names)|set(smooth_weights):
            mesh_obj.vertex_groups[bn].add([v.index],float((1-w)*groups.get(bn,0)+w*smooth_weights.get(bn,0)),'REPLACE')

# Two pose-space wool-panel correctives. A moving thigh tents its own front
# panel. Drive from the ACTUAL solved knee so the curb pose uses the same
# correction in the ACT2 and the animated .blend. The REST audit sees Basis.
mesh_obj.shape_key_add(name='Basis',from_mix=False)
for side,sign in [('l',1),('r',-1)]:
    key=mesh_obj.shape_key_add(name='Knee clearance '+side,from_mix=False)
    for v in mesh_obj.data.vertices:
        if not any(g.group==mesh_obj.vertex_groups['layer_coat'].index and g.weight>.5 for g in v.groups):
            continue
        x,y,z=v.co
        hem=smoothstep((.81-z)/.30)
        front=smoothstep((.035-y)/.17)
        panel=smoothstep((sign*x+.12)/.19)
        w=hem*front*panel
        key.data[v.index].co+=Vector((sign*.024*w,-.19*w,.020*w))
    prop='hem_'+side
    arm[prop]=0.
    key.slider_max=2.
    d=key.driver_add('value').driver
    for name,idtype,obj,path in [('bend','OBJECT',arm,'["'+prop+'"]'),('rest','ARMATURE',arm.data,'pose_position')]:
        v=d.variables.new();v.name=name;v.type='SINGLE_PROP'
        v.targets[0].id_type=idtype;v.targets[0].id=obj;v.targets[0].data_path=path
    d.expression='bend * (1 - rest)'

from coat_contact import install, bake_front_contact
install(mesh_obj)
# The lower-panel measurement is independent of sleeve compression. Evaluate
# the contact modifier once per final pose, after the bone edits are complete.
sleeve_mod=mesh_obj.modifiers['Coat | sleeve contact']
sleeve_mod.show_viewport=False
from comic_motion import prepare, TAKES, smooth
names,Q,stance,land,provenance=prepare(bvh_dir,actor_id)
j=names.index
scale=(L_THIGH_L+L_CALF_L)/(.397437+.337549)
Q*=scale
native_n=len(Q)
# Retain Seedance cadence; Kling's brisk capture travels farther per step here.
time_scale=1.26 if TAKES[actor_id][2]=='kling_full_curbs' else 1.06
native_clock=np.arange(native_n,dtype=float)
tick=np.full(native_n-1,time_scale)
# The source's nearly stationary curb drop is only seven frames long. The new
# approach adds horizontal travel, so lengthen the same effort locally.
if TAKES[actor_id][2]!='kling_full_curbs':
    strike=land[0][0]
    drop_dilation=1.85 if actor_id=='aunt_walker_seedance_8688' else 1.55
    tick+=drop_dilation*np.exp(-.5*((native_clock[:-1]+.5-strike+4)/5.5)**2)
    # The two expansive road swings immediately after the drop retain their
    # velocity profile under a slight, local time stretch.
    native_f=np.array([sum(w*f for key,f,w in row if key=='seedance_full_curbs') for row in provenance['source_frames']])
    for centre in [59,84]:tick+=.22*np.exp(-.5*((native_f[:-1]-centre)/6.)**2)
else:
    # The six-frame source windows spanning each side of the splice contribute
    # three shared samples. Ease the faster foot through the mid-road splice.
    for i,row in enumerate(provenance['source_frames']):
        if len(row)==2 and .1<row[0][2]<.9:
            dilation=2.95 if row[0][1]==114 else 1.25
            tick+=dilation*np.exp(-.5*((native_clock[:-1]-i)/2.5)**2)
clock=np.r_[0,np.cumsum(tick)]
N_SIM=int(round(clock[-1]))+1
u=np.interp(np.linspace(0,clock[-1],N_SIM),clock,native_clock)
def output_index(f):return int(np.argmin(abs(u-f)))
Q=np.stack([np.interp(u,np.arange(native_n),x) for x in Q.reshape(native_n,-1).T],axis=-1).reshape(N_SIM,len(names),3)
def V(b):
    return Q[:,j(b)]
DURATION=(N_SIM-1)/FPS_SIM
stance=[[(output_index(a),output_index(b)) for a,b in ss] for ss in stance]
land=[(output_index(f),si) for f,si in land]
contacts=sorted([(l,r,si) for si,row in enumerate(stance) for l,r in row],key=lambda e:(e[0],e[2]))
ci=[min((abs(l-f),k) for k,(l,r,s) in enumerate(contacts) if s==si)[1] for f,si in land]
raw_s=np.array([V('Foot_'+'LR'[si])[(l+r)//2,2] for l,r,si in contacts])
# Keep the size differences between adjacent steps within each zone. Solve the
# two edge positions between consecutive footprints, independent of source drift.
mark=np.r_[0,np.cumsum(np.clip(np.diff(raw_s),.32,.54))]
mids=[.5*(mark[i-1]+mark[i]) for i in ci]
start_off=raw_s[0]-V('Hips')[0,2]
end_off=raw_s[-1]-V('Hips')[-1,2]
target_s=np.interp(mark,[mark[0],*mids,mark[-1]],[np.clip(start_off,-.18,.18),S_CURB_L,S_CURB_R,TOTAL_DIST+np.clip(end_off,-.18,.18)])
per_foot=[]
for si in range(2):
    src=V('Foot_'+'LR'[si])[:,2]
    dest=src.copy()
    spans=[]
    for k,(l,r,s) in enumerate(contacts):
        if s!=si:continue
        dest[l:r+1]=target_s[k]
        spans.append((l,r))
    for (_,a),(b,_) in zip(spans,spans[1:]):
        t=np.linspace(0,1,b-a+1)
        trace=gauss(src,.85)[a:b+1]
        fraction=(trace-trace[0])/max(.07,trace[-1]-trace[0])
        # Recover a viable flight from a clipped or stationary take boundary.
        trust=float(np.clip((trace[-1]-trace[0]-.12)/.32,0,1))
        alpha=trust*np.clip(fraction,0,1)+(1-trust)*smooth(t)
        dest[a:b+1]=dest[a]+(dest[b]-dest[a])*alpha
    a=spans[0][0];b=spans[-1][1]
    dest[:a]=dest[a]+src[:a]-src[a]
    dest[b+1:]=dest[b]+src[b+1:]-src[b]
    per_foot.append(dest)
src_ankle=np.stack([V('Foot_'+s) for s in 'LR'],axis=1)
s_pelv_all=V('Hips')[:,2]+gauss(np.mean(np.array(per_foot).T-src_ankle[:,:,2],axis=1),4)
ramp=quintic(np.arange(N_SIM)/22)
s_pelv_all-=s_pelv_all[0]*(1-ramp)+(s_pelv_all[-1]-TOTAL_DIST)*(1-ramp[::-1])
def map_horizontal(points,route):
    base=np.array([path_frame_at_s(s) for s in route])
    return base[:,:2]+base[:,4:6]*points[:,0,None],np.arctan2(base[:,2],base[:,3]),route
cxz,yaw,_=map_horizontal(V('Hips'),s_pelv_all)
cxz=gauss(cxz,1.68)
root_traj=np.column_stack([cxz[:,0],terrain_y_vec(*cxz.T),cxz[:,1],yaw])
f_mid_road=int(np.argmin(abs(s_pelv_all-S_MID_ROAD)))
def glance(delay,duration):
    t=(np.arange(N_SIM)-f_mid_road)/FPS_SIM-delay
    return quintic((t+duration)/(.75*duration))*quintic((duration*1.22-t)/(1.08*duration))
glance_head=glance(0,1.15)
glance_neck=glance(.080,1.17)
glance_shld=glance(.17,1.20)

def plan_feet(pitch_adjustment):
    global foot_w, foot_contact, foot_pitch, foot_yaw, anchors_per_side, full_support
    global sole_points, pelv_world, hips_z, footstep_events
    foot_w=np.empty((N_SIM,2,3))
    foot_contact=np.zeros((N_SIM,2))
    foot_pitch=np.zeros((N_SIM,2))
    foot_yaw=np.zeros((N_SIM,2))
    anchors_per_side=[]
    patch_offset=np.zeros_like(foot_w)
    sole_points=[]
    for si,(s,sign) in enumerate(zip('LR',[1,-1])):
        # Sole vertices in foot-bone coordinates aligned to armature rest axes.
        ankle0=np.array(rest_head['foot_'+s.lower()])
        sole=np.array([list(v.co) for v in mesh_obj.data.vertices if sign*v.co.x>0 and v.co.z<.045 and
                       any(g.group==mesh_obj.vertex_groups['layer_boots'].index and g.weight>.5 for g in v.groups)])-ankle0
        sole_points.append(sole)
        ankle,toe=V('Foot_'+s),V('Toes_'+s)
        vec=toe-ankle
        rel_pitch=np.degrees(np.arctan2(-vec[:,1],np.linalg.norm(vec[:,[0,2]],axis=1)))
        plateaux=stance[si]
        centres=[(l+r)//2 for l,r in plateaux]
        rel_pitch-=np.median(rel_pitch[centres])
        # A stiff winter boot accommodates less metatarsal flex than the bare source.
        rp=gauss(np.clip(rel_pitch,-18,40),1.05)*.74
        az=np.arctan2(vec[:,0],vec[:,2])
        # Near-vertical toe markers have poorly conditioned yaw during toe-off.
        az=gauss(np.clip(az,-.50,.50),1.0)
        xz,_,_=map_horizontal(ankle,per_foot[si])
        floor=np.percentile(ankle[centres,1],35)
        airborne=np.maximum(0,ankle[:,1]-floor)
        anchors=[]
        yworld=yaw+az
        fixed=xz.copy()
        for l,r in plateaux:
            m=(l+r)//2
            anchor=np.median(xz[max(l,m-2):min(r,m+2)+1],axis=0)
            fyaw=float(np.median(yworld[max(l,m-2):min(r,m+2)+1]))
            ik=contacts.index((l,r,si))
            direction=np.array([math.sin(fyaw),math.cos(fyaw)])
            lateral=direction[::-1]*[1,-1]
            footprint=anchor+sole[:,0,None]*lateral-sole[:,1,None]*direction
            tx,tz=path_frame_at_s(target_s[ik])[2:4]
            for index,gain,bias,tilt,cz in [(ci[0],.125,4.04,.28,30.),(ci[1],.115,7.85,.328,27.3)]:
                distances=footprint[:,0]-bias-tilt*(footprint[:,1]-cz)
                margin=.092 if ik>=index else .078
                shift=max(0.,margin-distances.min()) if ik>=index else min(0.,-margin-distances.max())
                if shift:
                    nudge=np.array([tx,tz])*shift/(tx-tilt*tz)
                    anchor+=nudge
                    footprint+=nudge
            yworld[l:r+1]=fyaw
            # Ease observed rocker into a flat middle stance, retaining distinct
            # strike and release magnitudes per step. Align flat soles to road grade.
            k=np.arange(l,r+1)
            roll=1-smoothstep(np.minimum(k-l,r-k)/max(2.,.24*(r-l)))
            rp[l:r+1]*=roll
            foot_contact[l:r+1,si]=1
            fixed[l:r+1]=anchor
            anchors.append((l,r,anchor,fyaw))
        # Transport the captured 2-D swing, adding only the smooth endpoint error.
        # Same construction on the unwrapped orientation to prevent stance swivel.
        def connect(a,b):
            if b<=a:return
            ids=np.arange(a,b+1)
            t=quintic((ids-a)/(b-a))
            delta=(1-t[:,None])*(fixed[a]-xz[a])+t[:,None]*(fixed[b]-xz[b])
            fixed[ids]=xz[ids]+delta
            live=yaw+az
            yworld[ids]=live[ids]+(1-t)*(yworld[a]-live[a])+t*(yworld[b]-live[b])
        for (_,r,_,_),(l,_,_,_) in zip(anchors,anchors[1:]):connect(r,l)
        connect(0,anchors[0][0])
        connect(anchors[-1][1],N_SIM-1)
        anchors_per_side.append(anchors)
        # Smooth change of support height between contacts; the terrain envelope
        # includes the toe and heel so the leading edge clears the uphill curb.
        grounds=terrain_y_vec(*fixed.T)
        base=grounds.copy()
        desired_lift=airborne.copy()
        for l,r,_,_ in anchors: desired_lift[l:r+1]=0.
        for (_,a0,_,_),(b0,_,_,_) in zip(anchors,anchors[1:]):
            ids=np.arange(a0,b0+1)
            frac=(ids-a0)/(b0-a0)
            residual=ankle[ids,1]-((1-frac)*ankle[a0,1]+frac*ankle[b0,1])
            # Remove only the captured endpoint baseline. Rocker height is supplied
            # geometrically below and coincides with the source on the join.
            desired_lift[ids]=np.maximum(0.,residual)
            t=quintic(frac)
            base[ids]=(1-t)*grounds[a0]+t*grounds[b0]
        rp=gauss(rp,.82)
        rp=np.sign(rp)*np.maximum(0.,np.abs(rp)-.75)
        rp+=pitch_adjustment[:,si]
        # Limit isolated pitch-rate peaks before re-solving the sole envelope.
        for (_,off),(strike,_) in zip(plateaux,plateaux[1:]):
            limit=8.45
            for i in range(off+1,strike):rp[i]=np.clip(rp[i],rp[i-1]-limit,rp[i-1]+limit)
            for i in range(strike-1,off,-1):rp[i]=np.clip(rp[i],rp[i+1]-limit,rp[i+1]+limit)
        rocker_offset=np.zeros(N_SIM)
        # Roll the boot about successive common material points, integrating towards
        # heel strike and toe-off from flat support. Neutral placement stays exact.
        for l,r,anchor,ang in anchors:
            F=np.array([math.sin(ang),math.cos(ang)])
            L=np.array([F[1],-F[0]])
            slope=math.atan2(-(up_g[0]*F[0]+up_g[2]*F[1]),up_g[1])
            cross=-(up_g[0]*L[0]+up_g[2]*L[1])/up_g[1]
            ps=np.radians(rp[l:r+1])-slope
            yy=np.cos(ps[:,None])*sole[:,1]-np.sin(ps[:,None])*sole[:,2]
            zz=np.sin(ps[:,None])*sole[:,1]+np.cos(ps[:,None])*sole[:,2]
            v=zz+yy*math.tan(slope)-sole[:,0]*cross
            mask=v<np.percentile(v,3,axis=1)[:,None]+.001
            delta=[]
            for it in range(len(ps)-1):
                common=mask[it]&mask[it+1]
                if not common.any():
                    gap=np.maximum(v[it]-v[it].min(),v[it+1]-v[it+1].min())
                    common=gap<gap.min()+.001
                delta.append(np.median((yy[it+1]-yy[it])[common]))
            integrated=np.r_[0.,np.cumsum(delta)]
            rocker_offset[l:r+1]=integrated-integrated[np.argmin(abs(rp[l:r+1]))]
        terrain_envelope=np.empty(N_SIM)
        measured_clear=np.empty(N_SIM)
        raw_ankle_xz=gauss(xz,1.0)
        for f in range(N_SIM):
            # Pitch along the road tangent; fixed contact material point changes
            # from heel to forefoot during roll and is immobile during flat support.
            ang=yworld[f]
            slope=math.atan2(-(up_g[0]*math.sin(ang)+up_g[2]*math.cos(ang)),up_g[1])
            pitch=math.radians(rp[f])-slope
            cp,sp=math.cos(pitch),math.sin(pitch)
            sp0=math.sin(-slope); cp0=math.cos(-slope)
            # Rotate relative to the grade-aligned neutral sole about the lowest
            # material patch. Direction follows foot heading, including turnout.
            yloc=sole[:,1]*cp-sole[:,2]*sp
            zloc=sole[:,1]*sp+sole[:,2]*cp
            key=zloc+yloc*math.tan(slope)
            sel=key<=np.percentile(key,2)
            delta=np.median(sole[sel,1]*cp0-sole[sel,2]*sp0-yloc[sel])
            F=np.array([math.sin(ang),math.cos(ang)])
            L=np.array([F[1],-F[0]])
            axz=fixed[f]+F*(rocker_offset[f] if foot_contact[f,si] else -delta)
            sxz=axz+sole[:,0,None]*L-yloc[:,None]*F
            szmin=float(np.percentile(zloc,1))
            clearance_floor=float(np.percentile(terrain_y_vec(*sxz.T)-zloc,99))
            ay=max(base[f]-szmin+desired_lift[f],clearance_floor+desired_lift[f]*.25)-.002
            terrain_envelope[f]=clearance_floor-.002
            measured_clear[f]=ankle[f,1]-floor
            foot_w[f,si]=[axz[0],ay,axz[1]]
            patch_offset[f,si]=np.median(np.column_stack([sxz[:,0],ay+zloc,sxz[:,1]])[sel],axis=0)
            foot_pitch[f,si]=math.degrees(pitch)
            foot_yaw[f,si]=ang-yaw[f]
        # Join the measured ANKLE (not the sole) to the physically solved rocker
        # endpoints. Adding ankle height on top of a rotating sole double counts
        # push-off. Match measured positions against both endpoint corrections.
        swing_spans=[(r,l) for (_,r,_,_),(l,_,_,_) in zip(anchors,anchors[1:])]
        if anchors[0][0]>0:swing_spans.insert(0,(0,anchors[0][0]))
        if anchors[-1][1]<N_SIM-1:swing_spans.append((anchors[-1][1],N_SIM-1))
        for a0,b0 in swing_spans:
            ids=np.arange(a0,b0+1)
            frac=(ids-a0)/(b0-a0)
            t=quintic(frac)[:,None]
            measured=np.column_stack([raw_ankle_xz[ids,0],measured_clear[ids]+base[ids],raw_ankle_xz[ids,1]])
            offset0=foot_w[a0,si]-measured[0]
            offset1=foot_w[b0,si]-measured[-1]
            curve=measured+offset0*(1-t)+offset1*t
            # Cubic Hermite endpoint tangents, tapered over the first/last 28%.
            # This retains the source's interior velocity maximum and lateral bend.
            if a0>0 and len(ids)>3:
                dv=foot_w[a0,si]-foot_w[a0-1,si]-(curve[1]-curve[0])
                curve+=dv*(frac*(b0-a0)*(1-smoothstep(frac/.32)))[:,None]
            if b0<N_SIM-1 and len(ids)>3:
                dv=foot_w[b0+1,si]-foot_w[b0,si]-(curve[-1]-curve[-2])
                curve-=dv*((1-frac)*(b0-a0)*(1-smoothstep((1-frac)/.32)))[:,None]
            foot_w[ids,si]=curve
        # Terrain height under the *whole* shoe. Anticipate a raised lip using the
        # upper envelope of future/past sole requirements. Keep stance exact.
        for f in np.where(foot_contact[:,si]==0)[0]:
            ang=foot_yaw[f,si]+yaw[f]
            pr=math.radians(foot_pitch[f,si])
            yl=sole[:,1]*math.cos(pr)-sole[:,2]*math.sin(pr)
            zl=sole[:,1]*math.sin(pr)+sole[:,2]*math.cos(pr)
            xx=foot_w[f,si,0]+sole[:,0]*math.cos(ang)-yl*math.sin(ang)
            zz=foot_w[f,si,2]-sole[:,0]*math.sin(ang)-yl*math.cos(ang)
            terrain_envelope[f]=np.percentile(terrain_y_vec(xx,zz)-zl,99)-.002
        # Preserve the actual optical toe clearance against the rotated boot's
        # footprint, including the near-ground midswing minimum on each side.
        for a0,b0 in swing_spans:
            ids=np.arange(a0,b0+1)
            frac=(ids-a0)/(b0-a0)
            clear=toe[ids,1]-((1-frac)*toe[a0,1]+frac*toe[b0,1])
            # The capture's toe is a proximal marker. A small added clearance is
            # required over snow at the broadest part of the boot swing.
            if b0==N_SIM-1:
                # The clip ends before heel strike. Use the real toe height at this
                # sample; its chord to an assumed flat endpoint erases terminal swing.
                remaining=np.maximum(0.,toe[ids,1]-np.median(toe[centres,1]))
                terrain_envelope[ids]+=.84*remaining*smoothstep(frac/.28)
                foot_w[b0,si,1]=max(foot_w[b0,si,1],terrain_envelope[b0])
                continue
            if a0==0:continue
            terrain_envelope[ids]+=np.maximum(0.,clear)*.82+.013*smoothstep(np.minimum(frac,1-frac)/.28)
        fit_input=json.dumps([foot_w[:,si].tolist(),terrain_envelope.tolist(),swing_spans,FPS_SIM])
        fit_process=subprocess.run([str(repo/'.venv/bin/python'),str(work/'swing_fit.py')],
                                   input=fit_input,text=True,check=True,stdout=subprocess.PIPE)
        foot_w[:,si]=np.array(json.loads(fit_process.stdout))
        # Full support covers heel, sole and toe. Store its independent indicator
        # alongside flat-foot confidence, reduced during rigid boot roll.
        if si==0: full_support=np.zeros_like(foot_contact)
        full_support[:,si]=foot_contact[:,si]
        foot_contact[:,si]*=.65+.35*(1-smoothstep(np.abs(rp)/4.5))
        foot_contact[:,si]=gauss(foot_contact[:,si],.55)
    
    # The root rises over the grade with a load transfer centred between the two
    # soles. Keep the optical vertical residual, including gradual posture changes.
    gslope=np.array([road_y(x,z) for x,z in cxz])
    g_support=gslope+.125*(1-quintic((s_pelv_all-S_CURB_L+.40)/.88))+.115*quintic((s_pelv_all-S_CURB_R+.40)/.88)
    hip_raw=.5*(V('UpperLeg_L')[:,1]+V('UpperLeg_R')[:,1])
    leg_base=.5*(np.percentile(V('Foot_L')[:,1],12)+np.percentile(V('Foot_R')[:,1],12))
    hips_z=gauss(hip_raw-leg_base,2.8)+rest_head['foot_l'].z+g_support
    pelv_world=np.column_stack([cxz[:,0],hips_z,cxz[:,1]])
    footstep_events=[]
    for si,anchors in enumerate(anchors_per_side):
        for l,r,xz,fyaw in anchors:
            footstep_events.append(dict(u=round(float(l/(N_SIM-1)),4),x=round(float(xz[0]),4),z=round(float(xz[1]),4),y=round(float(ground_y(*xz)),4),yaw=round(float(fyaw),4),side='LR'[si],exact_sole=True))
    footstep_events.sort(key=lambda e:e['u'])
    print('Comic 4',actor_id,N_SIM,'curb contacts',ci,flush=True)
def solve_two_bone_ik_bl(hip: Vector, ankle_tgt: Vector, pole_dir: Vector, L1: float, L2: float):
    d_vec = ankle_tgt - hip
    dist = d_vec.length
    dist = min(L1+L2-1e-6,max(abs(L1-L2)+1e-6,dist))
    u = d_vec.normalized() if d_vec.length > 1e-6 else Vector((0, 0, -1))
    ankle_out = hip + u * dist
    cos_a = max(-1.0, min(1.0, (L1 * L1 + dist * dist - L2 * L2) / max(2.0 * L1 * dist, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_dir - u * pole_dir.dot(u)
    if bend.length < 1e-4:
        bend = Vector((0, -1, 0)) - u * Vector((0, -1, 0)).dot(u)
    bend.normalize()
    knee_out = hip + u * (L1 * cos_a) + bend * (L1 * sin_a)
    return knee_out, ankle_out

bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="POSE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"

def set_bone_aim(bname, target_dir_bl, weight=1.0, twist_deg=0.0):
    pb = arm.pose.bones[bname]; b = arm.data.bones[bname]
    tdir = Vector(target_dir_bl).normalized()
    if tdir.length < 1e-5: return
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    cur_dir = (p_mat.to_3x3() @ rest_dir[bname]).normalized()
    q_delta = cur_dir.rotation_difference(tdir)
    if weight < 1.0:
        q_delta = Quaternion((1, 0, 0, 0)).slerp(q_delta, weight)
    b_rot = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    q_loc = b_rot.inverted() @ q_delta @ b_rot
    if abs(twist_deg) > 1e-3:
        q_loc = q_loc @ Quaternion((0, 1, 0), math.radians(twist_deg))
    pb.rotation_quaternion = q_loc
    bpy.context.view_layer.update()

def set_bone_world_rot(bname, target_world_rot_q):
    pb = arm.pose.bones[bname]; b = arm.data.bones[bname]
    p_mat = (pb.parent.matrix @ pb.parent.bone.matrix_local.inverted()) if pb.parent else Matrix.Identity(4)
    cur_q = (p_mat @ b.matrix_local).to_3x3().to_quaternion()
    des_q = target_world_rot_q @ b.matrix_local.to_3x3().to_quaternion()
    pb.rotation_quaternion = cur_q.inverted() @ des_q
    bpy.context.view_layer.update()

def cam_to_bl_local(v_cam, yaw):
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    vx = v_cam[0] * cy + v_cam[2] * sy
    vy = v_cam[1]
    vz = -v_cam[0] * sy + v_cam[2] * cy
    return Vector((vx, -vz, vy))

def line_angles(left,right):
    line=V(left)-V(right)
    return gauss(-np.arctan2(line[:,2],line[:,0]),.8),gauss(-np.arctan2(line[:,1],line[:,0]),.8)
pyaw,proll=line_angles('UpperLeg_L','UpperLeg_R')
syaw,sroll=line_angles('UpperArm_L','UpperArm_R')
pyaw=gauss(pyaw,1.1)
syaw=gauss(syaw,1.1)
# Keep the source shoulder rotation relative to the hips; redirect slow turns
# into the route. The same heading correction rotates the sleeve directions.
turn=gauss(pyaw,12)*.78
pyaw-=turn
syaw-=turn
trunk=V('Neck')-V('Hips')
lean=gauss(np.arctan2(trunk[:,2],trunk[:,1]),1.2)
def xyz(p,r,y):
    return Quaternion((0,0,1),y) @ Quaternion((0,1,0),r) @ Quaternion((1,0,0),p)
def optical_dir(v):
    return Vector((float(v[0]),float(-v[2]),float(v[1])))

# Enforce true bilateral reach before solving, including actual rest hip offsets.
def plan_reach():
    global reach_loss
    reach_loss=np.zeros(N_SIM)
    for f in range(N_SIM):
        q=xyz(.025,proll[f],pyaw[f])
        for si,s in enumerate('lr'):
            delta=q @ (rest_head['thigh_'+s]-rest_head['pelvis'])
            base=rest_head['pelvis']+delta
            a_local=cam_to_bl_local(foot_w[f,si]-root_traj[f,:3],yaw[f])
            reach=(L_THIGH_L+L_CALF_L if si==0 else L_THIGH_R+L_CALF_R)-.001
            dz_max=math.sqrt(max(.01,reach**2-(base.x-a_local.x)**2-(base.y-a_local.y)**2))
            cap=root_traj[f,1]+a_local.z+dz_max-(base.z-HIP_Z_REST)
            reach_loss[f]=max(reach_loss[f],hips_z[f]-cap)
    # Plan the lowering before the trailing foot leaves the curb. A smooth upper
    # envelope of required compression keeps both IK targets reachable through transfer.
    padded=np.pad(reach_loss,8,mode='edge')
    spread=np.max(np.lib.stride_tricks.sliding_window_view(padded,17),axis=1)
    lowering=gauss(spread,3.4)+.008
    pelv_world[:,1]-=np.maximum(reach_loss,lowering)
    
def pose_mpfb_frame(f):
    for pb in arm.pose.bones:
        pb.location=(0,0,0)
        pb.rotation_quaternion=(1,0,0,0)
    root=root_traj[f,:3]
    off=Vector((0,0,pelv_world[f,1]-root[1]-HIP_Z_REST))
    arm.pose.bones['pelvis'].location=arm.data.bones['pelvis'].matrix_local.to_3x3().inverted()@off
    set_bone_world_rot('pelvis',xyz(.025,proll[f],pyaw[f]))
    cyaw=math.atan2(-root[0],-root[2])-yaw[f]
    cyaw=np.clip(math.atan2(math.sin(cyaw),math.cos(cyaw)),-1.08,1.08)
    for i,b in enumerate(('spine_01','spine_02','spine_03')):
        w=(i+1)/3
        set_bone_world_rot(b, xyz(lean[f]*(.18+.49*w),sroll[f]*w,
                             (1-w)*pyaw[f]+w*syaw[f]+w*.13*cyaw*glance_shld[f]))
    dl=root[0]-x_curb_left(root[2])
    dr=root[0]-x_curb_right(root[2])
    chin=.075*np.exp(-((dl+.29)/.48)**2)+.043*np.exp(-((dr+.18)/.40)**2)
    set_bone_world_rot('neck_01',xyz(.075+chin,.20*sroll[f],.35*syaw[f]+.52*cyaw*glance_neck[f]))
    set_bone_world_rot('head',xyz(.04+chin-.024*glance_head[f],.16*sroll[f],.16*syaw[f]*(1-glance_head[f])+math.radians(50)*glance_head[f]))
    for si,(side,s,sign) in enumerate([('L','l',1),('R','r',-1)]):
        sh,el,wr=[V(b+'_'+side)[f] for b in ('UpperArm','LowerArm','Hand')]
        glance_q=xyz(0,0,.13*cyaw*glance_shld[f]-turn[f])
        udir=optical_dir(el-sh).normalized()
        vdir=optical_dir(wr-el).normalized()
        # Comic frequently fits a straight forearm under the coat. Add a small
        # sagittal flexion offset, retaining the performance on both segments.
        vdir=Quaternion((1,0,0),math.radians(-17))@vdir
        udir.x=sign*max(.23,sign*udir.x)
        vdir.x=sign*max(-.06,sign*vdir.x)
        set_bone_aim('clavicle_'+s,glance_q@optical_dir(sh-V('Shoulder_'+side)[f]),.36)
        set_bone_aim('upperarm_'+s,glance_q@udir,twist_deg=sign*4)
        set_bone_aim('lowerarm_'+s,glance_q@vdir)
        set_bone_aim('hand_'+s,glance_q@vdir,.91,twist_deg=sign*7)
        for digit in ('index','middle','ring','pinky'):
            for seg,ang in [('01',20),('02',28),('03',16)]:
                name=f'{digit}_{seg}_{s}'
                if name in arm.pose.bones:
                    arm.pose.bones[name].rotation_quaternion=xyz(math.radians(ang),0,0)
        # The bending plane comes from the optical knee projection. Use a
        # forward prior close to extension where the plane is underdetermined.
        h,k,a=[V(b+'_'+side)[f] for b in ('UpperLeg','LowerLeg','Foot')]
        pole=optical_dir(k-(h+a)*.5)
        pole.x=np.clip(pole.x,-.045,.045)
        pole.y=min(-.06,pole.y-.065)
        target=cam_to_bl_local(foot_w[f,si]-root,yaw[f])
        hip=arm.pose.bones['thigh_'+s].head.copy()
        kpos,apos=solve_two_bone_ik_bl(hip,target,pole.normalized(),L_THIGH_L if si==0 else L_THIGH_R,L_CALF_L if si==0 else L_CALF_R)
        set_bone_aim('thigh_'+s,kpos-hip)
        set_bone_aim('calf_'+s,apos-kpos)
        set_bone_world_rot('foot_'+s,xyz(math.radians(foot_pitch[f,si]),0,foot_yaw[f,si]))
        arm['hem_'+s]=float(hem_controls[f,si])
        # The winter boot, including its sole, rocks as one unit.
    bpy.context.view_layer.update()

def bonepoint(name,tail=False):
    bone=arm.pose.bones[name]
    return np.array(bone.tail if tail else bone.head)
def to_world(points,f):
    c,s=math.cos(yaw[f]),math.sin(yaw[f])
    x,y,z=np.moveaxis(points,-1,0)
    return np.stack([c*x-s*y,z,-s*x-c*y],axis=-1)+root_traj[f,:3]
def export_frame(f):
    keys={'pelvis':('pelvis',False),'spine_03':('spine_03',True),'neck_01':('neck_01',False),'head_tail':('head',True)}
    for s in 'lr':
        keys.update({a+'_'+s:(b+'_'+s,tail) for a,b,tail in [
            ('thigh','thigh',False),('calf','calf',False),('foot','foot',False),('ball','ball',False),('ball_tail','ball',True),
            ('shoulder','upperarm',False),('elbow','lowerarm',False),('wrist','hand',False)]})
    pts={k:bonepoint(*v) for k,v in keys.items()}
    aw=to_world(np.array([pts['foot_l'],pts['foot_r']]),f)
    head=arm.pose.bones['head']
    hrot=(head.matrix@head.bone.matrix_local.inverted()).to_quaternion()
    face=hrot @ Vector((0,-1,0))
    return dict(f=f,t=f/FPS_SIM,pw=0.,root=root_traj[f].tolist(),glance=float(glance_head[f]),
                head_yaw_deg=math.degrees(math.atan2(face.x,-face.y)),
                support=full_support[f].tolist(),speed_mps=float(speed_of_f[f]),contact=foot_contact[f].tolist(),foot_pitch_deg=foot_pitch[f].tolist(),
                ankle_world=aw.tolist(),target_world=foot_w[f].tolist(),
                shoulder_world_y=to_world(pts['spine_03'],f)[1],**{k:v.tolist() for k,v in pts.items()})

# Estimate uncovered trouser intrusion against the front panel itself, so
# the lower coat only moves where the knee would actually break its surface.
adjust=np.zeros((N_SIM,2))
for iteration in range(3):
    plan_feet(adjust)
    plan_reach()
    if iteration==2:break
    for si,side in enumerate('LR'):
        for (_,a),(b,_) in zip(stance[si],stance[si][1:]):
            t=np.linspace(0,1,b-a+1)
            mid=round(.5*(a+b))
            root=root_traj[mid,:3]
            q=xyz(.025,proll[mid],pyaw[mid])
            hip=rest_head['pelvis']+q@(rest_head['thigh_'+side.lower()]-rest_head['pelvis'])
            hip.z+=pelv_world[mid,1]-root[1]-HIP_Z_REST
            target=cam_to_bl_local(foot_w[mid,si]-root,yaw[mid])
            h,k,ank=[V(name+'_'+side)[mid] for name in ('UpperLeg','LowerLeg','Foot')]
            pole=optical_dir(k-(h+ank)*.5)
            pole.x=np.clip(pole.x,-.045,.045)
            pole.y=min(-.06,pole.y-.065)
            knee,ankle=solve_two_bone_ik_bl(hip,target,pole.normalized(),L_THIGH_L if si==0 else L_THIGH_R,L_CALF_L if si==0 else L_CALF_R)
            shank=knee-ankle
            dors=math.degrees(math.atan2(-shank.y,shank.z))-foot_pitch[mid,si]
            goal=np.clip(dors,9.5,11.8) if iteration==0 else np.clip(dors,10,12.2)
            adjust[a:b+1,si]+=(dors-goal)*np.sin(np.pi*t)**2
provenance.update(output_to_composite_frame=u.tolist(),curb_strikes=[[int(l),int(si)] for l,si in land],support=stance,
                 target_contact_s_m=target_s.tolist(),source_scale=scale)
(out/'source.json').write_text(json.dumps(provenance,indent=1))
np.savez(out/'motion.npz',ankles=src_ankle,feet=foot_w,source_pelvis_lateral=V('Hips')[:,0],route_s=s_pelv_all,
         foot_pitch=foot_pitch,foot_yaw=foot_yaw+yaw[:,None],sup=full_support)
hem_controls=np.zeros((N_SIM,2))
if os.getenv('AUNT_POSE_CHECK'):
    speed_of_f=np.gradient(s_pelv_all)*FPS_SIM
    frames=[]
    for f in range(N_SIM):
        pose_mpfb_frame(f)
        frames.append(export_frame(f))
    (out/'pose_check.json').write_text(json.dumps(frames))
    sys.exit(0)
me=mesh_obj.data
me.calc_loop_triangles()
rest_xyz=np.array([v.co[:] for v in me.vertices])
def garment_indices(label):
    gi=mesh_obj.vertex_groups[label].index
    return np.array([v.index for v in me.vertices if any(g.group==gi and g.weight>.5 for g in v.groups)])
coat=np.zeros(len(rest_xyz),bool);coat[garment_indices('layer_coat')]=True
tri=np.array([t.vertices[:] for t in me.loop_triangles],dtype=int)
centre=rest_xyz[tri].mean(axis=1)
front_tri=tri[coat[tri].all(axis=1)&(centre[:,1]<-.065)&(centre[:,2]<.81)]
pants=garment_indices('layer_pants')
pants=pants[(rest_xyz[pants,1]<-.03)&(rest_xyz[pants,2]>.33)&(rest_xyz[pants,2]<.79)]
# Sample broad coverage, then keep a small safety gap for the unsampled cloth.
pants=pants[::2]
unit_shift=np.stack([rest_xyz[:,1]-np.array([v.co.y for v in me.shape_keys.key_blocks['Knee clearance '+side].data]) for side in 'lr'],axis=1)
deps=bpy.context.evaluated_depsgraph_get()
raw_weights=np.zeros_like(hem_controls)
for f in range(N_SIM):
    pose_mpfb_frame(f)
    ev=mesh_obj.evaluated_get(deps); posed=ev.to_mesh()
    coords=np.empty(len(rest_xyz)*3,np.float32);posed.vertices.foreach_get('co',coords)
    coords=coords.reshape(-1,3)
    ev.to_mesh_clear()
    tree=BVHTree.FromPolygons(coords,front_tri,all_triangles=True)
    deficits=[[],[]]
    for x,y,z in coords[pants]:
        hit,normal,face,_=tree.ray_cast(Vector((x,-1.4,z)),Vector((0,1,0)),2.)
        if hit is None:continue
        shortfall=hit.y+.006-y
        if shortfall<=0.:continue
        # Constrain the front-facing layer. At the open underside the ray may
        # hit a grazing side fold, which is not a front clearance constraint.
        if abs(normal.y)<.35:continue
        inf=unit_shift[front_tri[face]].mean(axis=0)
        si=int(np.argmax(inf))
        if inf[si]<.042:continue
        deficits[si].append(shortfall/inf[si])
    for si in range(2):
        if deficits[si]:raw_weights[f,si]=np.clip(np.percentile(deficits[si],97),0.,.90)
# A small spatial margin and temporal support either side of maximum flexion.
padded=np.pad(raw_weights,((1,1),(0,0)),mode='edge')
hem_controls=np.minimum(.64,1.02*gauss(np.maximum.reduce([padded[:-2],padded[1:-1],padded[2:]]),.9))
print('Coat controls',np.percentile(hem_controls,[25,50,90,100]),flush=True)
# Bake each pose once, before keying root translation. The same posed geometry
# feeds the ACT2 and the audit rig. Pack the linked atlas textures for portability.
bpy.context.preferences.filepaths.save_version=0
for image in bpy.data.images:
    if image.users and image.source=='FILE' and not image.packed_file and Path(bpy.path.abspath(image.filepath)).is_file():
        image.pack()
arm.animation_data_clear()
arm.rotation_mode='XYZ'
scene=bpy.context.scene
scene.render.fps=FPS_OUT
scene.frame_start=1
scene.frame_end=N_SIM
speed_of_f=np.gradient(s_pelv_all)*FPS_SIM
kin_frames=[]
me_rest = mesh_obj.data; me_rest.calc_loop_triangles(); uv_layer = me_rest.uv_layers.active.data; n_orig = len(me_rest.vertices)
head_v = np.zeros(n_orig, np.float32); upper_v = np.zeros(n_orig, np.float32); hem_v = np.zeros(n_orig, np.float32)
vg_name = {vg.index: vg.name for vg in mesh_obj.vertex_groups}; neck_z = float(rest_head["neck_01"].z)
for v in me_rest.vertices:
    hw, uw = 0.0, 0.0
    for g in v.groups:
        bn = vg_name.get(g.group, "")
        if bn == "head": hw += g.weight
        elif bn == "neck_01": hw += g.weight * 0.55
        if bn in ("spine_02", "spine_03", "clavicle_l", "clavicle_r"): uw += g.weight
    if v.co.z > neck_z - 0.02: hw = max(hw, min(1.0, (v.co.z - (neck_z - 0.02)) / 0.12))
    head_v[v.index] = min(1.0, hw); upper_v[v.index] = min(1.0, uw)
    if 0.35 < v.co.z < 0.70 and math.hypot(v.co.x, v.co.y) > 0.14:
        hem_v[v.index] = max(0.0, 1.0 - abs(v.co.z - 0.44) / 0.22) * 0.55

split_map, src_vidx, out_uvs, tri_indices = {}, [], [], []
for lt in me_rest.loop_triangles:
    tri = []
    for li in lt.loops:
        vi = me_rest.loops[li].vertex_index; uv = uv_layer[li].uv
        u_q = int(round(max(0.0, min(1.0, float(uv.x))) * 65535.0))
        v_q = int(round(max(0.0, min(1.0, 1.0 - float(uv.y))) * 65535.0))
        key = (vi, u_q, v_q)
        nvi = split_map.get(key)
        if nvi is None:
            nvi = len(src_vidx); split_map[key] = nvi; src_vidx.append(vi); out_uvs.append((u_q, v_q))
        tri.append(nvi)
    tri_indices.append(tri)
src_vidx = np.array(src_vidx, np.int32); tri_indices = np.array(tri_indices, np.uint32)
N_VERTS, N_TRIS = len(src_vidx), len(tri_indices)
out_sim_frames = list(range(N_SIM))
N_OUT = len(out_sim_frames)

def oct_encode(n_arr):
    s = np.abs(n_arr[:, 0]) + np.abs(n_arr[:, 1]) + np.abs(n_arr[:, 2]) + 1e-8
    e = n_arr[:, :2] / s[:, None]; neg = n_arr[:, 2] < 0
    ex, ey = e[neg, 0].copy(), e[neg, 1].copy()
    e[neg, 0] = (1.0 - np.abs(ey)) * np.where(ex >= 0, 1.0, -1.0)
    e[neg, 1] = (1.0 - np.abs(ex)) * np.where(ey >= 0, 1.0, -1.0)
    return np.clip(np.round(e[:, 0] * 127.0), -127, 127).astype(np.int8).view(np.uint8), np.clip(np.round(e[:, 1] * 127.0), -127, 127).astype(np.int8).view(np.uint8)

bounds_arr = np.zeros((N_OUT, 6), np.float32); anchors_arr = np.zeros((N_OUT, 16), np.float32); frames_u32 = np.zeros((N_OUT, N_VERTS, 2), np.uint32)
deps = bpy.context.evaluated_depsgraph_get(); co_buf = np.empty(n_orig * 3, np.float32); nrm_buf = np.empty(n_orig * 3, np.float32)

boot_indices=[]
for sign in (1,-1):
    boot_indices.append(np.array([v.index for v in mesh_obj.data.vertices if v.co.x*sign>0 and v.co.z<.045 and
                                  any(g.group==mesh_obj.vertex_groups['layer_boots'].index and g.weight>.5 for g in v.groups)]))
boot_clear=np.zeros((N_SIM,2))
boot_slip=np.full((N_SIM,2),np.nan)
last_pts=[None,None]
last_mask=[None,None]
for f in range(N_SIM):
    pose_mpfb_frame(f)
    kin_frames.append(export_frame(f))
    for prop in ('hem_l','hem_r'):
        arm.keyframe_insert(data_path='["'+prop+'"]',frame=f+1)

    for pb in arm.pose.bones:
        pb.keyframe_insert(data_path='rotation_quaternion',frame=f+1)
        if pb.name=='pelvis':pb.keyframe_insert(data_path='location',frame=f+1)
sleeve_mod.show_viewport=True
for f in range(N_SIM):
    scene.frame_set(f+1)
    bpy.context.view_layer.update()
    deps=bpy.context.evaluated_depsgraph_get()
    ev=mesh_obj.evaluated_get(deps)
    me=ev.to_mesh()
    me.vertices.foreach_get('co',co_buf)
    pts=to_world(co_buf.reshape(-1,3),f)
    ev.to_mesh_clear()
    for si,idx in enumerate(boot_indices):
        q=pts[idx]
        h=q[:,1]-terrain_y_vec(q[:,0],q[:,2])
        boot_clear[f,si]=np.percentile(h,1)
        mask=(h<np.percentile(h,3)+.001)
        if f and full_support[f,si] and full_support[f-1,si]:
            common=mask & last_mask[si]
            if common.any():
                boot_slip[f,si]=np.median(np.linalg.norm((q-last_pts[si])[common][:,[0,2]],axis=1))*1000
        last_mask[si],last_pts[si]=mask,q
    neck=to_world(bonepoint('neck_01'),f)
    head=to_world(bonepoint('head',True),f)
    mouth=neck*.45+head*.55+.11*np.array([math.sin(yaw[f]),0,math.cos(yaw[f])])
    feet=[]
    for si,s in enumerate('lr'):
        sole=.45*to_world(bonepoint('foot_'+s),f)+.55*to_world(bonepoint('ball_'+s),f)
        feet.extend([sole[0],max(0.,boot_clear[f,si]),sole[2],0.])
    anchors_arr[f]=[*neck,yaw[f],*mouth,road_y(*cxz[f]),*feet]

for f in range(N_SIM):
    dx,dy,dz=root_traj[f,:3]-root_traj[0,:3]
    c,s=math.cos(-yaw[0]),math.sin(-yaw[0])
    arm.location=Vector((c*dx+s*dz,s*dx-c*dz,dy))
    arm.rotation_euler=(0,0,yaw[f]-yaw[0])
    arm.keyframe_insert(data_path='location',frame=f+1)
    arm.keyframe_insert(data_path='rotation_euler',frame=f+1)
scene.frame_set(1)
# Resolve the packed pose-space drivers before measuring the additional drape.
# Freshly keyed shape-key drivers and their values after reload can differ in Blender.
rig_cache=work/'tmp'/actor_id/'keyed_rig.blend'
bpy.ops.wm.save_as_mainfile(filepath=str(rig_cache),compress=True)
bpy.ops.wm.open_mainfile(filepath=str(rig_cache))
keyed_mesh=bpy.data.objects['AuntUnified']
scene=bpy.context.scene
bake_front_contact(keyed_mesh,keyed_mesh.find_armature(),scene,work,repo,actor_id)
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(out/'audit.blend'),compress=True)
kin=dict(actor_id=actor_id,mode='comic4_astra',fps=FPS_SIM,frames=kin_frames)
(out/'kinematics.json').write_text(json.dumps(kin))
# Resolve the same evaluated scene that the studio judge and the end user open.
# Reloading also rebuilds Blender's driver dependency relations for the cloth.
bpy.ops.wm.open_mainfile(filepath=str(out/'audit.blend'))
loaded_mesh=bpy.data.objects['AuntUnified']
scene=bpy.context.scene
for f in range(N_SIM):
    scene.frame_set(f+1)
    obj=loaded_mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    surf=obj.to_mesh()
    surf.vertices.foreach_get('co',co_buf)
    surf.vertices.foreach_get('normal',nrm_buf)
    mx=np.array(obj.matrix_world)
    def street_axes(vectors):
        x,y,z=vectors.T
        c,s=math.cos(-yaw[0]),math.sin(-yaw[0])
        return np.column_stack([c*x+s*y,z,s*x-c*y])
    coords=co_buf.reshape(-1,3)@mx[:3,:3].T+mx[:3,3]
    p=(street_axes(coords)+root_traj[0,:3])[src_vidx]
    nr=street_axes(nrm_buf.reshape(-1,3)@np.linalg.inv(mx[:3,:3]))[src_vidx]
    obj.to_mesh_clear()
    bounds_arr[f,:3]=p.min(axis=0)
    bounds_arr[f,3:]=np.maximum(np.ptp(p,axis=0),1e-4)
    q=np.clip(np.round((p-bounds_arr[f,:3])/bounds_arr[f,3:]*65535),0,65535).astype(np.uint32)
    nx,ny=oct_encode(nr)
    frames_u32[f,:,0]=q[:,0]|(q[:,1]<<16)
    frames_u32[f,:,1]=q[:,2]|(nx.astype(np.uint32)<<16)|(ny.astype(np.uint32)<<24)

stat_u32 = np.zeros((N_VERTS, 3), np.uint32)
uv_arr = np.array(out_uvs, np.uint32)
stat_u32[:, 0] = uv_arr[:, 0] | (uv_arr[:, 1] << 16)
stat_u32[:, 1] = 44 | (42 << 8) | (44 << 16) | (230 << 24)
stat_u32[:, 2] = 90 | (np.clip(np.round(head_v[src_vidx]*255),0,255).astype(np.uint32)<<8) | (np.clip(np.round(upper_v[src_vidx]*255),0,255).astype(np.uint32)<<16) | (np.clip(np.round(hem_v[src_vidx]*255),0,255).astype(np.uint32)<<24)

bin_path = bundle_dir / f"actor_{actor_id}.bin"
with open(bin_path, "wb") as fp:
    fp.write(struct.pack("<4sIIIffII", b"ACT2", N_VERTS, N_TRIS, N_OUT, float(FPS_OUT), float(DURATION), 1, 0))
    fp.write(tri_indices.astype("<u4").tobytes())
    fp.write(stat_u32.astype("<u4").tobytes())
    fp.write(bounds_arr.astype("<f4").tobytes())
    fp.write(anchors_arr.astype("<f4").tobytes())
    fp.write(frames_u32.astype("<u4").tobytes())

# Register the stamp to the baked tread, including the web renderer's fixed
# 45 mm forward shift. A flat support frame is stable through heel/toe roll.
reverse={vi:i for i,vi in enumerate(src_vidx)}
for ev in footstep_events:
    si='LR'.index(ev['side']);side=ev['side']
    l,r=min(stance[si],key=lambda v:abs(v[0]/(N_SIM-1)-ev['u']))
    mid=(l+r)//2
    ii=np.array([reverse[int(vi)] for vi in boot_indices[si]])
    lo,hi=frames_u32[mid,ii].T
    points=np.column_stack([lo&65535,lo>>16,hi&65535])/65535*bounds_arr[mid,3:]+bounds_arr[mid,:3]
    fw=np.array([math.sin(ev['yaw']),math.cos(ev['yaw'])])
    lat=fw[::-1]*[1,-1]
    xz=points[:,[0,2]]
    centre=fw*np.percentile(xz@fw,[2,98]).mean()+lat*np.percentile(xz@lat,[2,98]).mean()
    reg=centre-.045*fw
    ev.update(x=float(reg[0]),z=float(reg[1]),y=ground_y(*reg),u=l/(N_SIM-1))
meta=json.loads((sd/'bundle/bundle.json').read_text())['events']['aunt_walker_cartwheel']
label,param,family=TAKES[actor_id]
meta.update(id=actor_id,file=bin_path.name,label=label,url_param=param,frames=N_SIM,fps=FPS_OUT,duration_s=DURATION,
            footsteps=footstep_events,verts=N_VERTS,tris=N_TRIS,tags=['human','target','alt',family,'comic4','mpfb2_pbr_act2'])
(out/'event_meta.json').write_text(json.dumps(meta,indent=2))
(out/'footsteps.json').write_text(json.dumps(footstep_events,indent=2))
flat=np.abs(np.diff(foot_pitch,axis=0))<1e-6
st=(full_support[:-1]>.5)&(full_support[1:]>.5)
measures=dict(
    source_frame_map_file="source.json",
    source_leg_scale=scale,source_time_scale=time_scale,street_arc_m=TOTAL_DIST,
    max_reach_adjustment_mm=np.max(reach_loss)*1000,
    mesh_contact_pairs=int(np.isfinite(boot_slip).sum()),
    mesh_contact_patch_p95_mm=np.nanpercentile(boot_slip,95),
    mesh_flat_patch_p95_mm=np.nanpercentile(boot_slip[1:][flat&st],95),
    mesh_flat_patch_max_mm=np.nanmax(boot_slip[1:][flat&st]),
    min_boot_clearance_mm=boot_clear.min()*1000,
    stance_boot_clearance_p05_p95_mm=np.percentile(boot_clear[full_support>.5]*1000,[5,95]).tolist(),
    max_ankle_ik_error_mm=np.max(np.linalg.norm(np.array([x['ankle_world'] for x in kin_frames])-foot_w,axis=-1))*1000,
    mid_street_frame=f_mid_road,peak_glance_yaw_deg=max(abs(x['head_yaw_deg']) for x in kin_frames),
    flat_pairs=int((flat&st).sum()),stance_pairs=int(st.sum()))
(out/'geometry_metrics.json').write_text(json.dumps(measures,indent=2))
print('BAKED',DURATION,measures,flush=True)
