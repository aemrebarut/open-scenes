"""Transfer native boot rolls and swing arcs onto a measured route (world Y-up)."""

import numpy as np


def runs(mask):
    return [
        (int(a), int(b - 1))
        for a, b in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    ]


def blend(t):
    return t * t * (3 - 2 * t)


def between(values, spans):
    for (_, end), (start, _) in zip(spans, spans[1:]):
        w = blend(np.linspace(0, 1, start - end + 1))
        w = w.reshape((-1,) + (1,) * (values.ndim - 1))
        values[end : start + 1] = (1 - w) * values[end] + w * values[start]
    values[: spans[0][0]] = values[spans[0][0]]
    values[spans[-1][1] + 1 :] = values[spans[-1][1]]


def place(ankles, boots, source_height, support, ground):
    targets = ankles.copy()
    floor_ref = np.zeros(support.shape)
    footprints = []
    limits = np.zeros(support.shape)
    for si, s in enumerate("LR"):
        spans = runs(support[:, si])
        shoe = boots[si]
        offset = shoe - ankles[:, si, None]
        source_low = shoe[:, :, 1].min(1) + source_height
        corr = np.zeros((len(ankles), 2))
        for a, b in spans:
            m = (a + b) // 2
            floor_ref[a : b + 1, si] = np.median(source_low[a : b + 1])
            # Rotate the boot about the currently loaded material point. Centre
            # each resulting roll on its observed mid-stance world position.
            for i in range(a + 1, b + 1):
                k = np.argmin((shoe[i, :, 1] + shoe[i - 1, :, 1]) * 0.5)
                corr[i] = corr[i - 1] - (shoe[i, k] - shoe[i - 1, k])[[0, 2]]
            corr[a : b + 1] -= corr[m].copy()
        between(corr, spans)
        between(floor_ref[:, si], spans)
        targets[:, si, 0] += corr[:, 0]
        targets[:, si, 2] += corr[:, 1]
        x = targets[:, si, 0, None] + offset[:, :, 0]
        z = targets[:, si, 2, None] + offset[:, :, 2]
        grounded = np.max(ground(x, z) - offset[:, :, 1], axis=1)
        limits[:, si] = grounded
        clearance = np.maximum(0, source_low - floor_ref[:, si])
        # Begin and end clearance continuously at the observed contacts.
        spans_air = runs(~support[:, si])
        for start, end in spans_air:
            u = np.arange(end - start + 1)
            clearance[start : end + 1] *= blend(
                np.clip(np.minimum(u + 1, end - start - u + 1) / 4, 0, 1)
            )
        clearance[support[:, si]] = 0
        # Bridge the terrain discontinuity progressively during the flight, with
        # the exact sole envelope still imposing a lower bound at the curb edge.
        levels = grounded + offset[:, :, 1].min(1)
        between(levels, spans)
        targets[:, si, 1] = (
            np.maximum(grounded, levels - offset[:, :, 1].min(1)) + clearance
        )
        for a, b in spans:
            m = (a + b) // 2
            sole = np.stack([x[m], z[m]], axis=1)
            footprints.append((a, m, si, sole))
    return targets, limits, footprints
