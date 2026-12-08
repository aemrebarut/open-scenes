"""Image-space evidence independent of rig exports. Retain visibility and missing frames."""

import argparse
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np


def measure(path, model, output):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise ValueError(f"Could not decode {path}")
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        min_pose_detection_confidence=0.35,
        min_tracking_confidence=0.40,
        num_poses=1,
        output_segmentation_masks=True,
    )
    points = []
    widths = []
    boxes = []
    motions = []
    previous = None
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as model:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            im = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            result = model.detect_for_video(im, round(1000 * len(points) / fps))
            pts = np.full((33, 3), np.nan)
            width = np.full(3, np.nan)
            box = np.full(4, np.nan)
            flow = np.full(3, np.nan)
            current = None
            if result.pose_landmarks:
                pts = np.array(
                    [(v.x * w, v.y * h, v.visibility) for v in result.pose_landmarks[0]]
                )
                mask = result.segmentation_masks[0].numpy_view().squeeze() > 0.5
                yy, xx = np.where(mask)
                if len(yy):
                    x0, x1 = np.percentile(xx, [0.5, 99.5])
                    y0, y1 = np.percentile(yy, [0.1, 99.9])
                    size = max(1, y1 - y0)
                    box = np.array([x0, y0, x1, y1])
                    window = max(12, round(size * 1.24))
                    center = ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                    def norm(image):
                        return cv2.resize(
                            cv2.getRectSubPix(image, (window, window), center), (96, 96)
                        )

                    current = (norm(gray), norm(mask.astype("uint8") * 255) > 127)
                    if previous is not None:
                        velocity = cv2.calcOpticalFlowFarneback(
                            previous[0], current[0], None, 0.5, 3, 13, 3, 5, 1.2, 0
                        )
                        visible = current[1] & previous[1]
                        trunk = visible.copy()
                        trunk[:27] = False
                        trunk[53:] = False
                        if np.count_nonzero(trunk) > 20:
                            mag = (
                                np.linalg.norm(
                                    velocity - np.median(velocity[trunk], axis=0),
                                    axis=2,
                                )
                                * fps
                                * 1.24
                                / 96
                            )
                            for k, (start, stop) in enumerate(
                                [(17, 40), (40, 64), (64, 87)]
                            ):
                                region = mag[start:stop][visible[start:stop]]
                                if region.size >= 8:
                                    flow[k] = np.percentile(region, 75)
                    for i, (a, b) in enumerate(
                        [(0.18, 0.42), (0.45, 0.68), (0.71, 0.93)]
                    ):
                        rows = mask[max(0, int(y0 + size * a)) : int(y0 + size * b)]
                        if len(rows):
                            width[i] = np.mean(rows.sum(1)) / size
            previous = current
            motions.append(flow)
            points.append(pts)
            widths.append(width)
            boxes.append(box)
    cap.release()
    np.savez_compressed(
        output, points=points, widths=widths, boxes=boxes, flow=motions, fps=fps
    )
    print(
        path.name,
        len(points),
        "detected",
        sum(np.isfinite(p[0, 0]) for p in points),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    measure(a.video, a.model, a.out)
