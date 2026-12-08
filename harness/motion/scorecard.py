"""Draw matched angle derivatives and phase portraits in source physical units."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def draw_card(candidate, source, path):
    a, fa = candidate
    b, fb = source
    im = Image.new("RGB", (960, 604), "#181e22")
    g = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=16)

    def label(x, y, s, color="#e8e9e4"):
        g.text((x, y), s, font=font, fill=color)

    label(20, 12, "Knee flexion through one crossing")
    colors = ["#f2ac72", "#72cde0"]
    label(585, 12, "source", colors[0])
    label(696, 12, "scene actor", colors[1])
    for col, side in enumerate(["l", "r"]):
        x = 26 + col * 477
        label(x, 48, "Left knee" if side == "l" else "Right knee")
        q = [np.asarray(b["knee_" + side]), np.asarray(a["knee_" + side])]
        for i, unit in enumerate(
            [
                "angle, degrees",
                "velocity, deg/s",
                "acceleration, deg/s^2",
                "jerk, deg/s^3",
            ]
        ):
            y = 85 + i * 96
            low = min(np.min(z) for z in q)
            high = max(np.max(z) for z in q)
            label(x, y, unit + "   " + format(high, ".3g") + " max")
            g.line([(x, y + 80), (x + 428, y + 80)], fill="#56606a")
            for z, c in zip(q, colors):
                pts = np.stack(
                    [
                        np.linspace(x, x + 428, len(z)),
                        y + 79 - 53 * (z - low) / max(high - low, 1e-8),
                    ],
                    axis=1,
                )
                g.line([tuple(p) for p in pts], fill=c, width=1)
            q = [np.gradient(z, 1 / r) for z, r in zip(q, [fb, fa])]
        label(x, 476, "Phase portrait · angle vs angular velocity")
        raw = [b["knee_" + side], a["knee_" + side]]
        curves = [
            np.column_stack([z, np.gradient(z) * r]) for z, r in zip(raw, [fb, fa])
        ]
        both = np.concatenate(curves)
        lo = both.min(0)
        span = np.maximum(np.ptp(both, axis=0), 1e-6)
        for z, c in zip(curves, colors):
            pts = (z - lo) / span * np.array([420, -73]) + [x, 584]
            g.line([tuple(p) for p in pts], fill=c, width=1)
    im.save(path)
