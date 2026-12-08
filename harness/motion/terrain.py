"""Terrain elevation providers: sloped plane + half-plane curbs, or arbitrary 2D XZ heightfield grids."""

from pathlib import Path
import numpy as np


def _load_heightfield(spec):
    if isinstance(spec, (str, Path)):
        d = np.load(spec)
        grid = np.asarray(d["grid"], dtype=np.float64)
        x_min, x_max = float(d["x_min"]), float(d["x_max"])
        z_min, z_max = float(d["z_min"]), float(d["z_max"])
    else:
        grid = np.asarray(spec["grid"], dtype=np.float64)
        x_min, x_max = float(spec["x_min"]), float(spec["x_max"])
        z_min, z_max = float(spec["z_min"]), float(spec["z_max"])
    # grid shape: (Nz, Nx) where row 0 = z_min, col 0 = x_min
    nz, nx = grid.shape

    def sample(x, z):
        xa = np.asarray(x, dtype=np.float64)
        za = np.asarray(z, dtype=np.float64)
        u = np.clip((xa - x_min) / max(x_max - x_min, 1e-9), 0.0, 1.0) * (nx - 1)
        v = np.clip((za - z_min) / max(z_max - z_min, 1e-9), 0.0, 1.0) * (nz - 1)
        i0 = np.floor(u).astype(np.int32)
        j0 = np.floor(v).astype(np.int32)
        i1 = np.minimum(i0 + 1, nx - 1)
        j1 = np.minimum(j0 + 1, nz - 1)
        fu = u - i0
        fv = v - j0
        h00 = grid[j0, i0]
        h10 = grid[j0, i1]
        h01 = grid[j1, i0]
        h11 = grid[j1, i1]
        out = (1.0 - fv) * ((1.0 - fu) * h00 + fu * h10) + fv * ((1.0 - fu) * h01 + fu * h11)
        return float(out) if np.ndim(x) == 0 and np.ndim(z) == 0 else out

    return sample


def terrain(scene_frame, pavements, heightfield=None):
    """Return a vectorized height(x, z) function for either a sloped-plane+curbs or a 2D heightfield."""
    if heightfield is not None:
        return _load_heightfield(heightfield)

    up = np.array(scene_frame["up"])

    def height(x, z):
        h = (scene_frame["ground_m"] - x * up[0] - z * up[2]) / up[1]
        for p in pavements:
            px, pz = p["point"]
            nx, nz = p["normal"]
            d = (x - px) * nx + (z - pz) * nz
            a = np.clip(
                (d + p.get("offset_m", 0.5 * p["transition_m"])) / p["transition_m"],
                0,
                1,
            )
            h = h + p["height_m"] * a * a * (3 - 2 * a)
        return h

    return height
