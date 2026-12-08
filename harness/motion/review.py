"""Capture a scene's performances, track them from the ACT2 bounds, and compare evidence."""

import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d

from fidelity import compare, kinematics, native, bandai
from inputs import resolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def store(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def act_bounds(scene, event):
    with (scene / "bundle" / event["file"]).open("rb") as f:
        magic, nv, nt, nf, fps, *_ = struct.unpack("<4sIIIffII", f.read(32))
        if magic != b"ACT2":
            raise ValueError("An ACT2 vertex cache is required")
        f.seek(32 + 12 * (nv + nt))
        bounds = np.fromfile(f, "<f4", nf * 6).reshape(nf, 6)
    return bounds, fps


class Movie:
    def __init__(self, path, w, h, fps):
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def frame(self, img):
        self.proc.stdin.write(np.ascontiguousarray(img).tobytes())

    def finish(self):
        self.proc.stdin.close()
        if self.proc.wait():
            raise ValueError("Review video encoding failed")


def tracked_movie(scene, event, air, video, geometry, out):
    b, fps = act_bounds(scene, event)
    # Track the path, preserving the person's stride-frequency rise and fall in the image.
    mid = gaussian_filter1d(b[:, :3] + b[:, 3:] / 2, 7, axis=0, mode="nearest")
    W, H = geometry["viewport"]
    ox, oy, *_ = geometry["crop_px"]
    cx = (0.5 + air["fx"] * mid[:, 0] / mid[:, 2]) * W - ox
    cy = (0.5 - air["fy"] * mid[:, 1] / mid[:, 2]) * H - oy
    height = 2.25 * air["fy"] / mid[:, 2] * H
    v = cv2.VideoCapture(str(video))
    rate = v.get(cv2.CAP_PROP_FPS)
    writer = Movie(out, 320, 320, rate)
    i = 0
    while True:
        ok, img = v.read()
        if not ok:
            break
        f = min(len(b) - 1, round(i * fps / rate))
        patch = cv2.getRectSubPix(
            img, (round(height[f]), round(height[f])), (cx[f], cy[f])
        )
        writer.frame(cv2.resize(patch, (320, 320), interpolation=cv2.INTER_CUBIC))
        i += 1
    v.release()
    writer.finish()
    if abs((i - 1) / rate - event["duration_s"]) > 0.1:
        raise ValueError("Capture and ACT2 clocks disagree")


def video_frame(cap, pos):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos))
    ok, img = cap.read()
    if not ok:
        raise ValueError(f"No decoded video frame {pos}")
    return img


def compare_movie(src, render, source_pose, render_pose, frames, source_fps, out):
    source = cv2.VideoCapture(str(src))
    live = cv2.VideoCapture(str(render))
    rate = live.get(cv2.CAP_PROP_FPS)
    sp = np.load(source_pose)
    rp = np.load(render_pose)

    def angles(pts):
        vals = []
        for side in (0, 1):
            a, b, c = [pts[j + side] for j in (23, 25, 27)]
            if min(a[2], b[2], c[2]) < 0.5:
                vals.append(np.nan)
                continue
            u = a[:2] - b[:2]
            v = c[:2] - b[:2]
            vals.append(
                np.degrees(
                    np.arccos(
                        np.clip(
                            -u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-8),
                            -1,
                            1,
                        )
                    )
                )
            )
        return np.array(vals)

    measures = []
    sil = []
    flow = []
    last_j = None
    writer = Movie(out, 640, 320, rate)
    previous = None
    last = None
    for i, target in enumerate(rp["points"]):
        src_t = (
            frames[min(len(frames) - 1, round(i / rate * source_fps))]["source_frame"]
            / source_fps
        )
        j = min(len(sp["points"]) - 1, round(src_t * float(sp["fps"])))
        if j != previous:
            if previous is not None and j == previous + 1:
                ok, last = source.read()
            else:
                last = video_frame(source, j)
            previous = j
        img = last
        box = sp["boxes"][j]
        if np.isfinite(box).all():
            x0, y0, x1, y1 = box
            size = max(12, round((y1 - y0) * 1.36))
            cx = (x0 + x1) * 0.5
            cy = (y0 + y1) * 0.5
            transform = np.float32([[1, 0, size * 0.5 - cx], [0, 1, size * 0.5 - cy]])
            img = cv2.warpAffine(
                last,
                transform,
                (size, size),
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(28, 28, 28),
            )
        ok, live_img = live.read()
        if not ok:
            raise ValueError("Render landmarks and video lengths disagree")
        writer.frame(np.concatenate([cv2.resize(img, (320, 320)), live_img], axis=1))
        measures.append([angles(sp["points"][j]), angles(target)])
        sil.append(rp["widths"][i] - sp["widths"][j])
        if last_j is not None and j >= last_j and j - last_j <= 0.2 * sp["fps"]:
            speed = (j - last_j) * rate / float(sp["fps"])
            flow.append(rp["flow"][i] - sp["flow"][j] * speed)
        last_j = j
    writer.finish()
    live.release()
    source.release()
    measures = np.array(measures)
    sil = np.array(sil)
    result = {}
    for side, k in enumerate("LR"):
        a, b = measures[:, :, side].T
        valid = np.isfinite(a) & np.isfinite(b)
        result[k] = dict(
            visible_frames=int(valid.sum()),
            coverage=float(valid.mean()),
            knee_mae_deg=float(np.mean(abs(a[valid] - b[valid])))
            if valid.any()
            else None,
            knee_correlation=float(np.corrcoef(a[valid], b[valid])[0, 1])
            if valid.sum() > 3 and min(a[valid].std(), b[valid].std()) > 1e-6
            else None,
        )
    finite = np.isfinite(sil).all(1)
    flow = np.asarray(flow).reshape(-1, 3)
    paired = np.isfinite(flow).all(1)
    return dict(
        sides=result,
        paired_flow=int(paired.sum()),
        flow_mae_body_heights_per_s=np.abs(flow[paired]).mean(0).tolist()
        if paired.any()
        else None,
        paired_silhouettes=int(finite.sum()),
        width_mae_in_body_heights=np.abs(sil[finite]).mean(0).tolist()
        if finite.any()
        else None,
    )


def montage(video, output):
    cap = cv2.VideoCapture(str(video))
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sheet = Image.new("RGB", (4 * 192, 192))
    for i, u in enumerate((0.16, 0.36, 0.65, 0.78)):
        im = video_frame(cap, round((nf - 1) * u))
        sheet.paste(Image.fromarray(im[:, :, ::-1]).resize((192, 192)), (i * 192, 0))
    cap.release()
    sheet.save(output, quality=91)


def trails(video, event, scene, air, geometry, output):
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = json.loads(
        (scene / "actors" / event["id"] / "kinematics.json").read_text()
    )["frames"]
    w, h = geometry["viewport"]
    ox, oy, *_ = geometry["crop_px"]
    canvas = Image.new("RGB", (800, 360), "#141922")
    draw = ImageDraw.Draw(canvas)
    for k, u in enumerate((0.19, 0.45, 0.72, 0.89)):
        f = round((n - 1) * u)
        win = min(f, round(0.58 * fps))
        samples = [video_frame(cap, t).astype(float) for t in range(f - win, f + 1, 2)]
        weights = np.linspace(0.45, 1, len(samples))
        ghost = np.average(samples, axis=0, weights=weights).astype("uint8")
        center = frames[round(u * (len(frames) - 1))]
        if "root" not in center:
            continue

        def project(row, key):
            yaw = row["root"][3]
            x, y, z = row[key]
            c, s = np.cos(yaw), np.sin(yaw)
            p = np.array([c * x - s * y, z, -s * x - c * y]) + row["root"][:3]
            return np.array(
                [
                    (0.5 + air["fx"] * p[0] / p[2]) * w - ox,
                    (0.5 - air["fy"] * p[1] / p[2]) * h - oy,
                ]
            )

        cx, cy = project(center, "pelvis")
        patch = cv2.getRectSubPix(ghost, (154, 164), (cx, cy))
        canvas.paste(
            Image.fromarray(patch[:, :, ::-1]).resize((200, 180)), (200 * k, 0)
        )
        for j in range(f - win, f + 1):
            row = frames[min(len(frames) - 1, round(j / fps * event["fps"]))]
            for chain, col in [
                (["thigh_l", "calf_l", "foot_l"], "#45d6ec"),
                (["thigh_r", "calf_r", "foot_r"], "#ef89bb"),
                (["pelvis", "spine_03", "head_tail"], "#ebb966"),
                (["shoulder_l", "elbow_l", "wrist_l"], "#86d997"),
            ]:
                if chain[0] not in row:
                    continue
                pts = [project(row, key) - [cx, cy] for key in chain]
                draw.line(
                    [(k * 200 + 100 + a * 1.12, 272 + b * 1.06) for a, b in pts],
                    fill=col,
                    width=2 if j == f else 1,
                )
    cap.release()
    canvas.save(output, quality=92)


def run(args):
    scene = args.scene.resolve()
    spec = json.loads(args.recipe.read_text())
    bundle = json.loads((scene / "bundle/bundle.json").read_text())
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    catalog = spec.get("baselines", []) + list(spec["candidates"])
    chosen = args.actor or catalog
    for actor in chosen:
        event = bundle["events"][actor]
        cfg = spec["candidates"].get(actor, {})
        folder = args.work / actor
        folder.mkdir(exist_ok=True, parents=True)
        output = out / actor
        output.mkdir(exist_ok=True)
        if args.bakes:
            for name in ["studio.mp4", "mesh_check.json"]:
                asset = args.bakes / actor / name
                if asset.exists():
                    shutil.copyfile(asset, output / name)
        capture = folder / "capture.json"
        vid = folder / "street.mp4"
        W, H = 2560, 1440
        if args.capture:
            from importlib import import_module

            sys.path.insert(0, str(ROOT / "harness/judges"))
            auto_crop = import_module("movement_eval").auto_actor_screen_crop
            x0, y0, x1, y1 = auto_crop(scene, actor, W, H)
            # Include padding for long exposure and for upper-body detection.
            xy = [max(0, x0 - 50), max(0, y0 - 28), min(W, x1 + 50), min(H, y1 + 28)]
            crop = ",".join(str(v / t) for v, t in zip(xy, [W, H, W, H]))
            cmd = [
                "node",
                str(ROOT / "harness/lib/capture_event.mjs"),
                "--scene",
                scene.name,
                "--fire",
                actor + "@0",
                "--width",
                str(W),
                "--height",
                str(H),
                "--duration",
                str(event["duration_s"]),
                "--fps",
                "24",
                "--crop",
                crop,
                "--mp4",
                str(vid),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            capture.write_text(result.stdout)
        cap = json.loads(capture.read_text())
        if (
            cap["errors"]
            or cap["renderer"] != "webgpu"
            or actor not in [f["id"] for f in cap["fires"]]
        ):
            raise ValueError("Capture audit does not match actor")
        geometry = cap.get("geometry") or args.geometry
        if not geometry:
            raise ValueError("Camera crop metadata required for tracking")
        tracked = output / "walk.mp4"
        tracked_movie(scene, event, bundle["air"], vid, geometry, tracked)
        montage(tracked, output / "poses.jpg")
        kin = scene / "actors" / actor / "kinematics.json"
        track = json.loads(kin.read_text())
        if "root" in track["frames"][0]:
            trails(vid, event, scene, bundle["air"], geometry, output / "trails.jpg")
        evidence = {
            "actor": actor,
            "capture": {
                k: cap[k]
                for k in ["renderer", "noise", "frames", "fps", "duration_s", "errors"]
            },
            "geometry": geometry,
        }
        if cfg:
            ref = kinematics(scene / "actors" / spec["guide"] / "kinematics.json")
            reference = spec["guide"]
            if "take" in cfg:
                take = spec["takes"][cfg["take"]]
                ref = native(
                    resolve(scene, args.assets, take["file"]),
                    spec["fps"],
                    spec.get("bones", {}),
                )
                reference = take["file"]
                if args.model and take.get("video"):
                    from pose_video import measure

                    raw = resolve(scene, args.assets, take["video"])
                    source = args.work / (raw.stem + ".flow.npz")
                    if not source.exists():
                        measure(raw, args.model, source)
                    pix = folder / "render.pose.npz"
                    measure(tracked, args.model, pix)
                    evidence["pixels"] = compare_movie(
                        raw,
                        tracked,
                        source,
                        pix,
                        track["frames"],
                        spec["fps"],
                        output / "reference.mp4",
                    )
            evidence["reference"] = reference
            from scorecard import draw_card

            candidate = kinematics(kin)
            from diagnostics import aligned, negative_controls, route_map

            evidence["fidelity"] = compare(candidate, ref)
            index = [
                row.get("source_frame", i) for i, row in enumerate(track["frames"])
            ]
            evidence["aligned_joint_angles"] = aligned(candidate, ref, index)
            evidence["control_experiments"] = negative_controls(ref)
            evidence["route"] = route_map(
                track["frames"], track["fps"], output / "route.png"
            )
            draw_card(candidate, ref, output / "derivatives.png")
            sys.path.insert(0, str(ROOT / "harness/judges"))
            from anim_debug import analyze_stage4, draw_derivatives_dashboard

            mechanics = analyze_stage4(scene, actor, None)
            draw_derivatives_dashboard(mechanics, None, output / "protrusion.png")
            store(
                output / "mechanics.json",
                {k: v for k, v in mechanics.items() if k != "_arrays"},
            )
            if (
                cfg["mode"] == "optical"
                and spec.get("optical_reference")
                and args.assets
                and (args.assets / spec["optical_reference"]).is_file()
            ):
                evidence["optical_take"] = compare(
                    kinematics(kin), bandai(args.assets / spec["optical_reference"])
                )
            evidence["textile"] = json.loads((kin.parent / "textile.json").read_text())
        store(output / "evidence.json", evidence)
    from gallery import build

    build(out, scene, spec, bundle)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scene", type=Path)
    p.add_argument("--recipe", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument(
        "--bakes",
        type=Path,
        help="Copy packed mesh audits and studio views from the bake directory",
    )
    p.add_argument("--assets", type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--actor", action="append")
    p.add_argument("--capture", action="store_true")
    p.add_argument(
        "--geometry",
        type=json.loads,
        help="Viewport/crop object for older capture logs",
    )
    run(p.parse_args())
