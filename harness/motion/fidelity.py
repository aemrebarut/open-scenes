"""Compare gait timing, left/right excursion, phase-space and spectral shape to a source."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.signal import find_peaks, welch
from scipy.stats import wasserstein_distance
from native import canonical


def flex(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(1) / np.maximum(
        np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12
    )
    return np.rad2deg(np.arccos(np.clip(-cos, -1, 1)))


def channels(get):
    result = {}
    for side in "lr":
        for label, keys in [
            ("knee", ("thigh", "calf", "foot")),
            ("elbow", ("shoulder", "elbow", "wrist")),
        ]:
            try:
                result[label + "_" + side] = flex(*(get(b + "_" + side) for b in keys))
            except KeyError:
                pass
    return result


def kinematics(path):
    kin = json.loads(Path(path).read_text())

    def get(k):
        return np.array([f[k] for f in kin["frames"]])

    return channels(get), float(kin["fps"])


def native(path, fps, bones):
    n, p, *_ = canonical(path, fps, {"pelvis": bones.get("pelvis", "pelvis")})
    alias = {"shoulder": "upperarm", "elbow": "lowerarm", "wrist": "hand"}

    def get(k):
        base, side = k.rsplit("_", 1)
        name = bones.get(
            k,
            bones.get(
                alias.get(base, base) + "_" + side, alias.get(base, base) + "_" + side
            ),
        )
        if name not in n:
            raise KeyError(name)
        return p[:, n.index(name)]

    return channels(get), float(fps)


def bandai(path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stages"))
    from aunt_astra_capture import read_bvh

    names, p, dt = read_bvh(path)
    alias = {
        "thigh": "UpperLeg",
        "calf": "LowerLeg",
        "foot": "Foot",
        "shoulder": "UpperArm",
        "elbow": "LowerArm",
        "wrist": "Hand",
    }

    def get(k):
        b, s = k.rsplit("_", 1)
        return p[:, names.index(alias[b] + "_" + s.upper())]

    return channels(get), 1 / dt


def describe(q, fps):
    q = np.asarray(q, float)
    peaks, _ = find_peaks(
        q, prominence=max(4, np.ptp(q) * 0.20), distance=max(1, round(0.55 * fps))
    )
    periods = np.diff(peaks) / fps
    if len(periods) < 2:
        return None
    hz = 1 / np.median(periods)
    freq, power = welch(q, fs=fps, nperseg=min(len(q), max(24, round(6 * fps))))
    bands = freq / hz
    total = power[(bands >= 0.45) & (bands < 8)].sum()
    energy = [
        float(power[(bands >= lo) & (bands < hi)].sum() / max(total, 1e-12))
        for lo, hi in [(0.45, 1.5), (1.5, 3.5), (3.5, 8)]
    ]
    d = q
    moments = []
    for i in range(4):
        moments.append(
            float(np.percentile(np.abs(d - np.median(d)) if i == 0 else np.abs(d), 95))
        )
        d = np.gradient(d, 1 / fps)
    v = np.gradient(q, 1 / fps)
    amp = float(np.percentile(q, 95) - np.percentile(q, 5))
    return dict(
        cycles=len(periods),
        stride_s=float(np.mean(periods)),
        stride_cv=float(np.std(periods, ddof=1) / np.mean(periods)),
        excursion_deg=amp,
        d0_d3_p95=moments,
        harmonic_power=energy,
        velocity_skew=float(np.mean(((v - v.mean()) / max(v.std(), 1e-8)) ** 3)),
    )


def compare(candidate, source):
    a, afps = candidate
    b, bfps = source
    rows = {}
    for k in sorted(set(a) & set(b)):
        da, db = describe(a[k], afps), describe(b[k], bfps)
        if da is None or db is None:
            continue
        # Distances in phase space projected on eight fixed directions. Use the
        # reference scales for both signals so flattening a walk carries a cost.
        qa = np.column_stack([a[k], np.gradient(a[k]) * afps])
        qb = np.column_stack([b[k], np.gradient(b[k]) * bfps])
        scale = np.maximum(
            np.percentile(qb, 90, axis=0) - np.percentile(qb, 10, axis=0), 1
        )
        directions = np.linspace(0, np.pi, 8, endpoint=False)
        d = np.stack([np.cos(directions), np.sin(directions)])
        phase = np.mean(
            [
                wasserstein_distance(x, y)
                for x, y in zip(((qa / scale) @ d).T, ((qb / scale) @ d).T)
            ]
        )
        rows[k] = dict(
            candidate=da,
            source=db,
            phase_distance=float(phase),
            harmonic_distance=float(
                0.5
                * np.abs(np.subtract(da["harmonic_power"], db["harmonic_power"])).sum()
            ),
            stride_cv_delta=da["stride_cv"] - db["stride_cv"],
            velocity_skew_delta=da["velocity_skew"] - db["velocity_skew"],
        )
    if not all(k in rows for k in ["knee_l", "knee_r"]):
        raise ValueError("Need three observable knee cycles per side")

    def asym(label):
        left, right = [rows["knee_" + s][label]["excursion_deg"] for s in "lr"]
        return (left - right) / (0.5 * (left + right))

    return dict(
        channels=rows,
        knee_excursion_asymmetry=dict(
            candidate=asym("candidate"), source=asym("source")
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kinematics", type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--source-kinematics", type=Path)
    group.add_argument("--native-glb", type=Path)
    group.add_argument("--bandai-bvh", type=Path)
    p.add_argument("--bones", type=Path, help="Optional JSON canonical-to-rig bone map")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    track = kinematics(a.kinematics)
    if a.native_glb:
        ref = native(
            a.native_glb, track[1], json.loads(a.bones.read_text()) if a.bones else {}
        )
    elif a.bandai_bvh:
        ref = bandai(a.bandai_bvh)
    else:
        ref = kinematics(a.source_kinematics)
    data = compare(track, ref)
    data["reference"] = (a.native_glb or a.bandai_bvh or a.source_kinematics).name
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
