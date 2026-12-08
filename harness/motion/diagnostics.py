"""Source-aligned joint error and localized navigation anomalies for review cards."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from fidelity import compare


def aligned(candidate, reference, index):
    a, _ = candidate
    b, _ = reference
    result = {}
    for k in sorted(set(a) & set(b)):
        ref = np.interp(index, np.arange(len(b[k])), b[k])
        error = a[k] - ref
        result[k] = {
            "mean_abs_deg": float(np.mean(abs(error))),
            "p95_abs_deg": float(np.percentile(abs(error), 95)),
            "correlation": float(np.corrcoef(a[k], ref)[0, 1])
            if min(a[k].std(), ref.std()) > 1e-7
            else None,
        }
    return result


def negative_controls(reference):
    channels, fps = reference
    rng = np.random.default_rng(17)
    versions = {
        "identity": channels,
        "smoothed_125ms": {
            k: gaussian_filter1d(v, 0.125 * fps) for k, v in channels.items()
        },
        "jitter_3deg": {k: v + rng.normal(0, 3, len(v)) for k, v in channels.items()},
    }
    return {
        name: {
            k: round(
                float(
                    np.mean(
                        [
                            row[k]
                            for joint, row in cmp["channels"].items()
                            if joint.startswith("knee")
                        ]
                    )
                ),
                5,
            )
            for k in ["phase_distance", "harmonic_distance"]
        }
        for name, c in versions.items()
        for cmp in [compare((c, fps), reference)]
    }


def route_map(frames, fps, path):
    root = np.array([f["root"] for f in frames])
    xz = root[:, [0, 2]]
    # Signed progression along a slowly varying local tangent, preserving turns.
    tangent = np.column_stack((np.sin(root[:, 3]), np.cos(root[:, 3])))
    speed = (np.gradient(xz, axis=0) * tangent).sum(1) * fps
    ankles = np.array([f["ankle_world"] for f in frames])
    ankle = (np.gradient(ankles[:, :, [0, 2]], axis=0) * tangent[:, None, :]).sum(
        2
    ) * fps
    mask = np.array([f["support"] for f in frames], bool)
    sheet = Image.new("RGB", (900, 186), "#181e22")
    d = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    rows = [
        ("Root below 0.10 m/s", speed < 0.1),
        ("Root reversing", speed < -0.04),
        ("Left swing reversals", (~mask[:, 0]) & (ankle[:, 0] < -0.18)),
        ("Right swing reversals", (~mask[:, 1]) & (ankle[:, 1] < -0.18)),
    ]
    for i, (label, flags) in enumerate(rows):
        y = 12 + i * 36
        d.text((12, y), label, font=font, fill="#e8e9e4")
        d.rectangle((215, y + 2, 874, y + 16), fill="#405759")
        for f in np.flatnonzero(flags):
            x = 215 + f / (len(flags) - 1) * 659
            d.rectangle(
                (x, y + 2, x + max(1, 659 / len(flags)), y + 16), fill="#e4956c"
            )
    d.text((216, 155), "0 s", font=font, fill="#c8c9c5")
    d.text((808, 155), f"{(len(frames) - 1) / fps:.2f} s", font=font, fill="#c8c9c5")
    sheet.save(path)
    return dict(
        min_forward_m_s=float(speed.min()),
        max_forward_m_s=float(speed.max()),
        slow_frames=int(rows[0][1].sum()),
        reverse_frames=int(rows[1][1].sum()),
        swing_reversal_frames=[int(flags.sum()) for _, flags in rows[2:]],
    )
