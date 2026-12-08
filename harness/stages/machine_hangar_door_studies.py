#!/usr/bin/env python3
"""
Render 4 physically-grounded organic door-opening alternatives for `wall_hangar`
(keeping exact t=3.0..8.6 s wide-open compatibility with `louver_interceptor` launch
AND standalone `wall_hangar` empty-bay playback!):

  A) cold_stiction   : Freezing rubber gasket break-free pop + cold-oil hydraulic push + damped stop bounce + winter wind sway
  B) crack_pause     : Eerie two-stage crack ajar (14° peek pause) -> deliberate hydraulic swing -> wind breath -> aligned latch close
  C) spring_inertial : Passive spring-pop unlatch -> real inertia + gravity/wind swing -> stay-arm metal bounce + lively wind sway -> winch pull-shut
  D) heavy_hydraulic : Heavy armored-door slow break-free -> subtle cold-hinge bind drag at ~32° -> dead-damped vault stop -> firm seal seat

Run 4 options in parallel across worker GPUs 0..3:
  blender -b --factory-startup --python harness/stages/machine_hangar_door_studies.py -- --variant cold_stiction --gpu 0
"""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from harness.stages.machine_wall_hangar_build import solve_stay_arm_angle


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--hangar", default="scenes/01c-dusk-corner/machines/wall_hangar/wall_hangar.blend")
    ap.add_argument("--out", default="scenes/01c-dusk-corner/machines/wall_hangar/door_studies")
    ap.add_argument("--variant", choices=["cold_stiction", "crack_pause", "spring_inertial", "heavy_hydraulic"], required=True)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--spp", type=int, default=8)
    ap.add_argument("--width", type=int, default=854)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--gpu", type=int, default=0)
    return ap.parse_args(argv)


def smooth5(x):
    x = max(0.0, min(1.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def smooth3(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def wind_sway(t, t_open, t_close, amp_deg=1.1, seed=0.0):
    """Organic multi-frequency winter street gust torque acting on the open metal door."""
    env = smooth3((t - t_open) / 0.45) * (1.0 - smooth3((t - (t_close - 0.35)) / 0.35))
    if env <= 1e-4:
        return 0.0
    g = (
        0.50 * math.sin(t * 1.35 + seed)
        + 0.30 * math.sin(t * 2.90 + 1.4 + seed * 1.7)
        + 0.20 * math.sin(t * 5.40 + 2.7 + seed * 0.6)
    )
    return amp_deg * env * g


def simulate_door_profile(variant, fps=24, duration=12.0):
    """
    Simulate 1D rotational rigid-body door dynamics (with real hinge friction, stiction,
    stay-arm mechanical stop spring-damper, actuator torque, and winter wind gusts) at 480 Hz!
    Returns list of (t, door_deg, latch_deg) per frame.
    """
    n_frames = int(round(fps * duration)) + 1
    dt_f = 1.0 / fps
    sub = 20
    dt = dt_f / sub  # 480 Hz!

    # Rigid-body rotational inertia of steel cabinet door (~1.65 kg, 0.36 m wide -> I ≈ 0.072 kg·m²)
    I_door = 0.072
    if variant == "heavy_hydraulic":
        I_door = 0.145  # armored heavy door feel!

    theta = 0.0       # rad (0 = closed, + = open)
    omega = 0.0       # rad/s
    latch = 0.0       # 0..1 (0 = locked, 1 = unlatched 90°)
    stuck = True      # cold rubber gasket stiction state!

    out = []

    for k in range(n_frames):
        t_f = k * dt_f
        n_sub = 0 if k == 0 else sub
        for s in range(n_sub):
            t = (t_f - dt_f) + (s + 1) * dt
            deg = math.degrees(theta)

            if variant == "cold_stiction":
                # 0.00..0.42s: cam-lock clicks open with tiny metallic snap
                if t < 0.42:
                    latch = smooth3(t / 0.38) + 0.04 * math.sin(t * 38.0) * math.exp(-t * 6.0)
                elif t < 11.35:
                    latch = 1.0
                else:
                    latch = 1.0 - smooth3((t - 11.35) / 0.55)

                # Cold winter gasket stiction: actuator strains 0.42..0.78s -> crisp pop free at 0.78s!
                tau_act = 0.0
                c_damp = 0.58
                stop_deg = 96.5
                if 0.42 <= t < 0.78:
                    # Building hydraulic pressure against frozen weather-seal -> tiny 1.4° flex/creak!
                    strain = smooth3((t - 0.42) / 0.36)
                    tau_act = 1.65 * strain + 0.18 * math.sin((t - 0.42) * 55.0) * strain
                    # Frozen rubber seal spring pulls back until break-free!
                    tau_act -= 48.0 * theta + 1.8 * omega
                elif 0.78 <= t < 2.85:
                    if stuck:
                        stuck = False
                        omega += 0.95  # Crisp gasket pop-free impulse!
                    # Cold hydraulic oil pushes smoothly with subtle organic pressure ripple
                    u_p = (t - 0.78) / 2.07
                    tgt = math.radians(96.5) * smooth5(u_p)
                    # Slight cold-viscosity ripple
                    ripple = 0.08 * math.sin(u_p * 11.0)
                    tau_act = 4.6 * (tgt - theta) - 0.72 * omega + ripple
                    c_damp = 0.42
                elif 2.85 <= t < 8.65:
                    # Open hold: stay-arm holds softly around 96° while winter wind flutters the steel door!
                    w_deg = wind_sway(t, 2.7, 8.65, amp_deg=1.35, seed=0.4)
                    # Subtle aerodynamic air-pressure nudge when drone kicks out at t=3.05..3.35s
                    kick_nudge = 1.1 * math.sin(math.pi * max(0.0, min(1.0, (t - 3.05) / 0.30))) if 3.05 <= t <= 3.35 else 0.0
                    tgt = math.radians(96.0 + w_deg + kick_nudge)
                    tau_act = 3.2 * (tgt - theta) - 0.52 * omega
                    c_damp = 0.30
                elif 8.65 <= t < 11.35:
                    # Weighted hydraulic close with gentle deceleration into rubber gasket compression!
                    u_c = (t - 8.65) / 2.70
                    if u_c < 0.86:
                        tgt = math.radians(96.0 * (1.0 - smooth5(u_c / 0.86)) + 2.2 * smooth5(u_c / 0.86))
                    else:
                        # Final 2.2° firm rubber-gasket compression pull!
                        tgt = math.radians(2.2 * (1.0 - smooth3((u_c - 0.86) / 0.14)))
                    tau_act = 5.2 * (tgt - theta) - 0.82 * omega
                    c_damp = 0.45
                else:
                    tau_act = -35.0 * theta - 2.0 * omega

                # Mechanical stay-arm end-stop at stop_deg (damped steel rebound!)
                tau_stop = 0.0
                if deg > stop_deg:
                    over = math.radians(deg - stop_deg)
                    tau_stop = -18.0 * over - 0.95 * max(0.0, omega)
                if theta < 0.0:
                    tau_stop += -120.0 * theta - 3.2 * min(0.0, omega)

                alpha = (tau_act + tau_stop - c_damp * omega) / I_door

            elif variant == "crack_pause":
                # Eerie, cautious two-stage "crack ajar -> peek pause -> deliberate full swing"!
                if t < 0.35:
                    latch = smooth3(t / 0.32)
                elif t < 11.40:
                    latch = 1.0
                else:
                    latch = 1.0 - smooth3((t - 11.40) / 0.52)

                c_damp = 0.52
                stop_deg = 96.0
                if t < 0.35:
                    tau_act = -45.0 * theta - 2.0 * omega
                elif t < 1.00:
                    # Stage 1: Crack ajar ~14° (like checking the street!)
                    tgt = math.radians(14.5 * smooth5((t - 0.35) / 0.65))
                    tau_act = 5.8 * (tgt - theta) - 0.85 * omega
                elif t < 1.62:
                    # Tense 0.62 s cautious pause at 14.5° with micro wind breath!
                    breath = 0.45 * math.sin((t - 1.00) * 5.2)
                    tgt = math.radians(14.5 + breath)
                    tau_act = 4.5 * (tgt - theta) - 0.70 * omega
                elif t < 2.85:
                    # Stage 2: Smooth decisive swing from 14.5° -> 96.5°!
                    u2 = (t - 1.62) / 1.23
                    tgt = math.radians(14.5 + 82.0 * smooth5(u2))
                    tau_act = 6.2 * (tgt - theta) - 0.72 * omega
                elif t < 8.65:
                    w_deg = wind_sway(t, 2.80, 8.65, amp_deg=1.05, seed=1.9)
                    tgt = math.radians(96.0 + w_deg)
                    tau_act = 3.5 * (tgt - theta) - 0.58 * omega
                elif t < 10.60:
                    # Close smoothly to 9° ajar
                    u_c1 = (t - 8.65) / 1.95
                    tgt = math.radians(96.0 - 87.0 * smooth5(u_c1))
                    tau_act = 5.0 * (tgt - theta) - 0.80 * omega
                elif t < 10.88:
                    # Brief 0.28 s alignment hesitation at 9° before firm pull-shut!
                    tgt = math.radians(8.5)
                    tau_act = 4.2 * (tgt - theta) - 0.75 * omega
                elif t < 11.40:
                    u_c2 = (t - 10.88) / 0.52
                    tgt = math.radians(8.5 * (1.0 - smooth3(u_c2)))
                    tau_act = 7.5 * (tgt - theta) - 0.95 * omega
                else:
                    tau_act = -45.0 * theta - 2.4 * omega

                tau_stop = 0.0
                if deg > stop_deg:
                    tau_stop = -22.0 * math.radians(deg - stop_deg) - 0.85 * max(0.0, omega)
                if theta < 0.0:
                    tau_stop += -120.0 * theta - 3.5 * min(0.0, omega)

                alpha = (tau_act + tau_stop - c_damp * omega) / I_door

            elif variant == "spring_inertial":
                # Passive spring-pop unlatch -> real inertial gravity/wind swing -> authentic stay-arm metal bounce -> cable reel close!
                if t < 0.24:
                    latch = smooth3(t / 0.20)  # Crisp sharp solenoid unlatch snap!
                elif t < 11.45:
                    latch = 1.0
                else:
                    latch = 1.0 - smooth3((t - 11.45) / 0.45)

                c_damp = 0.095  # Very low hinge friction -> real free-swinging inertia!
                stop_deg = 98.5
                tau_act = 0.0
                if t < 0.24:
                    tau_act = -60.0 * theta - 2.5 * omega
                elif t < 0.44:
                    # Concealed spring plunger pops door open with real initial angular momentum!
                    tau_act = 1.45 * math.sin(math.pi * (t - 0.24) / 0.20)
                elif t < 8.65:
                    # Free-swinging steel door carried by slight wall tilt + steady winter breeze + gusts!
                    # Gentle outward breeze bias keeps it resting against the stay-arm stop with lively natural sway!
                    gust = (
                        0.16
                        + 0.14 * math.sin(t * 1.45 + 0.5)
                        + 0.11 * math.sin(t * 3.15 + 2.1)
                        + 0.06 * math.sin(t * 6.20 + 0.3)
                    )
                    # Add initial opening assist if still below 80° so it reliably clears by t=2.4 s
                    assist = 0.32 * smooth3((82.0 - deg) / 40.0) if t < 2.2 else 0.0
                    tau_act = gust + assist
                elif t < 11.45:
                    # Two-beat concealed winch/cable reel-in (slight tension tug -> steady draw -> crisp latch click!)
                    u_c = (t - 8.65) / 2.80
                    if u_c < 0.12:
                        # Initial cable take-up tug off the stop
                        tgt = math.radians(95.0 - 10.0 * smooth3(u_c / 0.12))
                    else:
                        u2 = (u_c - 0.12) / 0.88
                        tgt = math.radians(85.0 * (1.0 - smooth5(u2)))
                    tau_act = 3.8 * (tgt - theta) - 0.62 * omega
                    c_damp = 0.22
                else:
                    tau_act = -70.0 * theta - 2.8 * omega

                # Authentic springy metal stay-arm end-stop (audible visual bounce: 101° -> 90° -> 97° -> 94°!)
                tau_stop = 0.0
                if deg > stop_deg:
                    over = math.radians(deg - stop_deg)
                    tau_stop = -28.0 * over - 0.42 * omega
                if theta < 0.0:
                    # Tiny metal-on-rubber closed bounce when door seats!
                    tau_stop += -140.0 * theta - 2.6 * omega

                alpha = (tau_act + tau_stop - c_damp * omega) / I_door

            else:  # heavy_hydraulic
                # Heavy armored-vault door: deliberate mechanical twist -> slow heavy heave -> subtle cold-hinge bind drag around 32° -> dead-damped vault stop!
                if t < 0.58:
                    # Stepped heavy cam-lock engagement (two-detent twist!)
                    u_l = t / 0.58
                    latch = 0.45 * smooth3(u_l / 0.40) + 0.55 * smooth3((u_l - 0.45) / 0.55)
                elif t < 11.20:
                    latch = 1.0
                else:
                    u_l = (t - 11.20) / 0.72
                    latch = 1.0 - (0.55 * smooth3(u_l / 0.48) + 0.45 * smooth3((u_l - 0.52) / 0.48))

                c_damp = 1.15  # Heavy viscous hydraulic damping!
                stop_deg = 95.5
                if t < 0.58:
                    tau_act = -60.0 * theta - 3.0 * omega
                elif t < 2.95:
                    u_o = (t - 0.58) / 2.37
                    tgt = math.radians(95.5 * smooth5(u_o))
                    # Subtle real cold-hinge mechanical drag/bind centered at 32° (slows momentarily then powers cleanly through!)
                    bind = 0.85 * math.exp(-((deg - 32.0) / 8.5) ** 2) * (1.0 if omega > 0 else 0.0)
                    tau_act = 9.5 * (tgt - theta) - 1.65 * omega - bind
                elif t < 8.65:
                    # Rock-solid heavy mass: barely moves in the wind (±0.38° heavy micro-tremor)
                    w_deg = wind_sway(t, 2.95, 8.65, amp_deg=0.38, seed=3.1)
                    tgt = math.radians(95.5 + w_deg)
                    tau_act = 7.5 * (tgt - theta) - 1.60 * omega
                elif t < 11.20:
                    u_c = (t - 8.65) / 2.55
                    tgt = math.radians(95.5 * (1.0 - smooth5(u_c)))
                    bind = 0.65 * math.exp(-((deg - 32.0) / 8.5) ** 2) * (-1.0 if omega < 0 else 0.0)
                    tau_act = 9.2 * (tgt - theta) - 1.75 * omega - bind
                else:
                    tau_act = -85.0 * theta - 4.0 * omega

                tau_stop = 0.0
                if deg > stop_deg:
                    tau_stop = -40.0 * math.radians(deg - stop_deg) - 2.4 * max(0.0, omega)
                if theta < 0.0:
                    tau_stop += -180.0 * theta - 5.5 * min(0.0, omega)

                alpha = (tau_act + tau_stop - c_damp * omega) / I_door

            omega += alpha * dt
            theta += omega * dt
            if theta < -0.004:
                theta = -0.004
                omega = max(0.0, omega)

        out.append((t_f, max(0.0, math.degrees(theta)), max(0.0, min(1.0, latch)) * 90.0))
    return out


def setup_cycles(scene, spp=8, gpu_idx=0):
    scene.render.engine = "CYCLES"
    scene.cycles.samples = spp
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs:
        cp = prefs.preferences
        for dev in ("OPTIX", "CUDA"):
            try:
                cp.compute_device_type = dev
                cp.get_devices()
                devs = [d for d in cp.devices if d.type == dev]
                if devs:
                    for d in cp.devices:
                        d.use = False
                    devs[gpu_idx % len(devs)].use = True
                    scene.cycles.device = "GPU"
                    print(f"[cycles] {dev} GPU #{gpu_idx % len(devs)}", flush=True)
                    return
            except Exception:
                pass
    scene.cycles.device = "CPU"


def build_wall_stage(scene):
    # Clean crisp plaster-grey wall & dramatic raking studio light so hinges, stay-arm, latch & bounce read vividly!
    m_wall = bpy.data.materials.new("StageWall")
    m_wall.use_nodes = True
    m_wall.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.32, 0.31, 0.34, 1.0)
    m_wall.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.88

    bm = bmesh.new()
    bmesh.ops.create_grid(
        bm, x_segments=1, y_segments=1, size=3.0,
        matrix=Matrix.Translation((0.0, -0.003, 0.25)) @ Matrix.Rotation(math.radians(90.0), 4, "X"),
    )
    me = bpy.data.meshes.new("_wall")
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new("_wall", me)
    o.data.materials.append(m_wall)
    scene.collection.objects.link(o)

    w = bpy.data.worlds.new("StudyWorld")
    scene.world = w
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.14, 0.16, 0.22, 1.0)
    bg.inputs["Strength"].default_value = 0.75

    for lname, lpos, lrot, energy, size, col in [
        ("Key",  (-0.95, 1.25, 0.95), (math.radians(52), 0, math.radians(-140)), 58.0, 0.7, (1.0, 0.92, 0.82)),
        ("Rim",  ( 1.05, 0.75, 0.70), (math.radians(60), 0, math.radians(125)),  40.0, 0.6, (0.78, 0.86, 1.0)),
        ("Fill", ( 0.05, 1.10, -0.25),(math.radians(105), 0, math.radians(180)), 14.0, 0.9, (0.85, 0.88, 0.96)),
    ]:
        ld = bpy.data.lights.new(lname, "AREA")
        ld.energy = energy
        ld.size = size
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(lpos)
        lo.rotation_euler = lrot


def main():
    args = parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    trace = simulate_door_profile(args.variant, fps=args.fps, duration=args.duration)
    n_frames = len(trace)
    (out_dir / f"trace_{args.variant}.json").write_text(json.dumps({
        "variant": args.variant,
        "fps": args.fps,
        "duration": args.duration,
        "samples": [{"t": round(t, 4), "door_deg": round(d, 3), "latch_deg": round(l, 2)} for t, d, l in trace],
    }))
    print(f"[{args.variant}] max_deg={max(d for _,d,_ in trace):.1f}°, t=3.0s->{trace[int(3*args.fps)][1]:.1f}°, t=8.5s->{trace[int(8.5*args.fps)][1]:.1f}°", flush=True)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args.hangar).resolve()))
    scene = bpy.context.scene
    scene.render.fps = args.fps
    scene.frame_start = 0
    scene.frame_end = n_frames - 1
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    # Remove old cameras/lights from asset file so our clean study rig drives the shot
    for o in list(bpy.data.objects):
        if o.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(o, do_unlink=True)

    build_wall_stage(scene)
    setup_cycles(scene, spp=args.spp, gpu_idx=args.gpu)

    arm = bpy.data.objects["WallHangarRig"]
    arm.animation_data_clear()
    arm.animation_data_create()
    arm.animation_data.action = bpy.data.actions.new(f"Door_{args.variant}")

    pb_door = arm.pose.bones["B_Door"]
    pb_latch = arm.pose.bones["B_Latch"]
    pb_stay = arm.pose.bones["B_StayArm"]
    for pb in (pb_door, pb_latch, pb_stay):
        pb.rotation_mode = "XYZ"

    yaw0, _ = solve_stay_arm_angle(0.0)
    for k, (t_f, door_deg, latch_deg) in enumerate(trace):
        ang_rad = -math.radians(door_deg)
        pb_door.rotation_euler = (0.0, ang_rad, 0.0)
        pb_door.keyframe_insert("rotation_euler", frame=k)

        pb_latch.rotation_euler = (0.0, math.radians(latch_deg), 0.0)
        pb_latch.keyframe_insert("rotation_euler", frame=k)

        yaw, _ = solve_stay_arm_angle(ang_rad)
        pb_stay.rotation_euler = (0.0, yaw - yaw0, 0.0)
        pb_stay.keyframe_insert("rotation_euler", frame=k)

    # Crisp 3/4 camera matching Scene 01c's perspective (looking from left-front so latch, door swing & stay-arm all pop!)
    cd = bpy.data.cameras.new("StudyCam")
    cd.lens = 42.0
    cam = bpy.data.objects.new("StudyCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = Vector((-0.62, 0.92, 0.28))
    tgt = Vector((0.06, 0.14, 0.25))
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()

    tmp_dir = out_dir / f"_tmp_{args.variant}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for f in tmp_dir.glob("f_*.png"):
        f.unlink()

    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.image_settings.file_format = "PNG"

    for k in range(n_frames):
        scene.frame_set(k)
        scene.render.filepath = str(tmp_dir / f"f_{k:04d}.png")
        bpy.ops.render.render(write_still=True)

    mp4_path = out_dir / f"door_{args.variant}.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(args.fps),
        "-i", str(tmp_dir / "f_%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "fast",
        str(mp4_path),
    ], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in tmp_dir.glob("f_*.png"):
        f.unlink()
    tmp_dir.rmdir()
    print(f"[done] {mp4_path}", flush=True)


if __name__ == "__main__":
    main()
