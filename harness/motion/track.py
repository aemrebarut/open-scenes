"""Contact-constrained vertical tracking. Preserve the source where terrain permits it."""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import Bounds, minimize
from scipy.sparse import diags, csr_matrix
from contacts import runs, between


def vertical(reference, lower, upper, weight):
    # Penalize changes of acceleration relative to the reference's low-frequency
    # body motion. Hard bounds are the actual rotated sole and anatomical reach.
    n = len(reference)
    D = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)).tocsr()
    w = weight
    velocity_shape = gaussian_filter1d(reference, 1.45, mode="nearest")
    curve = D @ velocity_shape

    def cost(x):
        dist = x - reference
        bend = D @ x - curve
        return 0.5 * np.sum(w * dist**2) + 24 * np.sum(bend**2), w * dist + 48 * (
            D.T @ bend
        )

    sol = minimize(
        cost,
        np.clip(reference, lower, upper),
        jac=True,
        bounds=Bounds(lower, upper),
        method="L-BFGS-B",
        options={"maxiter": 1200, "ftol": 1e-13, "gtol": 1e-8},
    )
    if not sol.success:
        raise ValueError(sol.message)
    return sol.x


def track(path):
    z = np.load(path)
    target = z["target"].copy()
    orig = z["ankle"]
    sup = z["support"]
    grounded = z["grounded"]
    for si in range(2):
        # A flat stance remains grounded. During swing allow the obstacle envelope
        # to shape a continuous landing instead of forcing clearance to zero.
        ref = target[:, si, 1]
        high = np.where(sup[:, si], grounded[:, si] + 0.001, np.inf)
        target[:, si, 1] = vertical(ref, grounded[:, si], high, np.ones(len(ref)))
    load = gaussian_filter1d(sup.astype(float), 1.8, axis=0, mode="nearest") + 0.015
    load /= load.sum(1, keepdims=True)
    shifts = target - orig
    # Two planted boots jointly determine root translation in double support.
    # Remove shake from the contact correction, leaving the input performance.
    dxz = gaussian_filter1d(
        (shifts * load[:, :, None]).sum(1)[:, [0, 2]], 2.0, axis=0, mode="nearest"
    )
    floor = z["grounded"] + z["boot_low"] - orig[:, :, 1]
    # Preserve articulated height above the loaded sole while the ground plane
    # itself changes gradually across the finite double-support transition.
    h = gaussian_filter1d((floor * load).sum(1), 2.5, mode="nearest") - z[
        "boot_low"
    ].min(1)
    spans = [runs(side) for side in sup.T]
    n, m = len(h), sum(map(len, spans))
    weights = np.zeros((n, 2, m))
    offset = 0
    for si, steps in enumerate(spans):
        for a, b in steps:
            weights[a : b + 1, si, offset] = 1
            offset += 1
        between(weights[:, si], steps)
    W = csr_matrix(weights.reshape(n * 2, m))
    D = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)).tocsr()
    hip = z["hips"]
    raw = target[:, :, [0, 2]] - hip[:, :, [0, 2]]
    height = h[:, None] + hip[:, :, 1] - target[:, :, 1]

    def cost(v):
        root = v[:n]
        stamps = v[n:]
        delta = raw + (W @ stamps).reshape(n, 2, 2) - root[:, None]
        dist = np.sqrt((delta**2).sum(2) + height**2)
        excess = np.maximum(0, dist - z["lengths"] + 0.004)
        force = 650 * excess[:, :, None] * delta / np.maximum(dist[:, :, None], 1e-8)
        bend = D @ root
        energy = (
            0.5 * np.sum((root - dxz) ** 2)
            + 6 * np.sum(stamps**2)
            + 130 * np.sum(bend**2)
            + 325 * np.sum(excess**2)
        )
        rg = root - dxz + 260 * (D.T @ bend) - force.sum(1)
        sg = 12 * stamps + W.T @ force.reshape(n * 2, 2)
        return energy, np.vstack([rg, sg]).ravel()

    initial = np.vstack([dxz, np.zeros((m, 2))])
    result = minimize(
        lambda x: cost(x.reshape(-1, 2)),
        initial.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1800, "ftol": 1e-12},
    )
    if not result.success:
        raise ValueError(result.message)
    offsets = result.x.reshape(-1, 2)
    dxz = offsets[:n]
    target[:, :, [0, 2]] += (W @ offsets[n:]).reshape(n, 2, 2)
    # Horizontal adjustments change the inclination and occasionally the curb
    # occupied by a boot. Re-ground using every sole sample at its new footprint.
    if "sole_x" in z:
        from terrain import terrain
        import json

        cfg = json.loads(str(z["ground_spec"]))
        ground = terrain(cfg["frame"], cfg["pavements"])
        for si in range(2):
            x = z["sole_x"][si] + target[:, si, 0, None]
            zz = z["sole_z"][si] + target[:, si, 2, None]
            bound = np.max(ground(x, zz) - z["sole_y"][si], axis=1)
            ref = target[:, si, 1] + bound - grounded[:, si]
            target[:, si, 1] = vertical(
                ref, bound, np.where(sup[:, si], bound + 0.001, np.inf), np.ones(n)
            )
    d = target[:, :, [0, 2]] - (hip[:, :, [0, 2]] + dxz[:, None, :])
    max_y = (
        target[:, :, 1]
        + np.sqrt(np.maximum(0.001, z["lengths"] ** 2 - (d * d).sum(2)))
        - hip[:, :, 1]
    )
    ceiling = max_y.min(1) - 0.0006
    h = vertical(h, np.full(len(h), -np.inf), ceiling, np.ones(len(h)))
    np.savez(Path(path).with_name("tracked.npz"), target=target, dxz=dxz, height=h)


if __name__ == "__main__":
    track(sys.argv[1])
