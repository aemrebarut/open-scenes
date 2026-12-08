"""Plan native time, support and route samples before the Blender mesh bake."""

import json
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from native import canonical
from inputs import resolve


def intervals(mask, minimum=3):
    starts, stops = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2).T
    return [(int(a), int(b - 1)) for a, b in zip(starts, stops) if b - a >= minimum]


def prepare(scene, spec, candidate, assets, out):
    fps = spec["fps"]
    bones = spec.get("bones", {})
    hip_name = bones.get("pelvis", "pelvis")
    take = spec["takes"][candidate["take"]]
    names, rel, delta, pelvis, hip, angle, parents, offsets, bind = canonical(
        resolve(scene, assets, take["file"]), fps, {"pelvis": hip_name}, with_bind=True
    )
    t = np.arange(len(hip))
    heading = np.stack((np.sin(angle), -np.cos(angle)), axis=1)
    lateral = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    trend = gaussian_filter1d(hip[:, :2], 0.65 * fps, axis=0, mode="nearest")
    forward = np.r_[
        0, np.cumsum(np.linalg.norm(np.diff(trend, axis=0), axis=1))
    ] + np.sum((hip[:, :2] - trend) * heading, axis=1)
    forward -= forward[0]
    side = np.sum((hip[:, :2] - trend) * lateral, axis=1)
    support = np.zeros((len(t), 2), bool)
    for si, s in enumerate("lr"):
        speeds = []
        for label in ("foot_" + s, "ball_" + s):
            p = rel[:, names.index(bones.get(label, label))]
            xy = hip[:, :2] + lateral * p[:, 0, None] - heading * p[:, 1, None]
            speeds.append(np.linalg.norm(np.gradient(xy, axis=0), axis=1) * fps)
        # Separate stationary shoes from swing by their ground-relative velocity.
        for a, b in intervals(np.minimum(*speeds) < 0.36, 4):
            support[a : b + 1, si] = True
    if candidate.get("contacts") == "body-relative-walk":
        # A generated walk can translate both shoes with the root even in midstance.
        # Identify the rearward part of each foot's local ellipse independently of
        # its unreliable global speed. This rule applies only to walking takes.
        ankle = np.stack(
            [rel[:, names.index(bones.get("foot_" + s, "foot_" + s))] for s in "lr"],
            axis=1,
        )
        rearward = np.gradient(ankle[:, :, 1], axis=0) * fps
        height = ankle[:, :, 2] + hip[:, 2, None]
        for si in range(2):
            moving_back = rearward[:, si] > 0.1 * np.percentile(rearward[:, si], 80)
            for a, b in intervals(moving_back):
                support[a : b + 1, si] = True
        # Short double-air intervals in a walking take use the lower shoe.
        for f in np.flatnonzero(~support.any(1)):
            support[f, int(np.argmin(height[f]))] = True
    if any(len(intervals(s)) < 3 for s in support.T):
        raise ValueError("Native take has too few measured supports to place a walker")

    path = np.asarray(spec["route"], float)
    curve = CubicHermiteSpline(
        np.arange(len(path)),
        path,
        (np.vstack([path[1:], path[-1]]) - np.vstack([path[0], path[:-1]])) * 0.5,
    )
    samples = curve(np.linspace(0, len(path) - 1, 1500))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(samples, axis=0), axis=1))]
    # Fit the two ends and leave each stride's measured braking and push-off intact.
    if forward[-1] < 0.1 or arc[-1] < 0.1:
        raise ValueError("Expected a locomoting take and a nondegenerate route")
    distance = forward * arc[-1] / forward[-1]
    tangent = np.gradient(samples, arc, axis=0)
    yaw = np.interp(distance, arc, np.unwrap(np.arctan2(tangent[:, 0], tangent[:, 1])))
    xz = np.column_stack([np.interp(distance, arc, col) for col in samples.T])
    xz += side[:, None] * np.column_stack([np.cos(yaw), -np.sin(yaw)])
    if candidate["mode"] == "layered":
        # Assign each optical foot strike a measured source phase of the same side.
        # Reuse whole source strides with a short quaternion crossfade at each wrap.
        guide = json.loads((scene / "bundle/bundle.json").read_text())["events"][
            spec["guide"]
        ]
        gf = np.array(
            [
                round(e["u"] * (guide["frames"] - 1))
                for e in guide["footsteps"]
                if e["side"] == "L" and e["u"] > 0
            ]
        )
        sf = np.array([a for a, b in intervals(support[:, 0]) if a > 0])
        if len(sf) < 3 or len(gf) < 2:
            raise ValueError("Need at least two complete strides per layer")
        tid = np.arange(guide["frames"])
        k = np.interp(tid, gf, np.arange(len(gf), dtype=float))
        k[tid < gf[0]] = (tid[tid < gf[0]] - gf[0]) / (gf[1] - gf[0])
        k[tid > gf[-1]] = len(gf) - 1 + (tid[tid > gf[-1]] - gf[-1]) / (gf[-1] - gf[-2])
        # Each passage gets the original clip once. Repeat from the same planted foot.
        phase = k % (len(sf) - 1)
        src = np.interp(phase, np.arange(len(sf)), sf)
    else:
        src = t
    np.savez_compressed(
        out,
        names=names,
        parents=parents,
        offsets=offsets,
        bind=bind,
        delta=Rotation.from_matrix(delta.reshape(-1, 3, 3))
        .as_quat()
        .reshape(*delta.shape[:2], 4),
        pelvis=Rotation.from_matrix(pelvis).as_quat(),
        hip=hip,
        source_time=src,
        root_xz=xz,
        yaw=yaw,
        support=support,
        relative=rel,
        route_m=arc[-1],
        fps=fps,
    )
