"""Plate gate: is a candidate a copy of its seed, or a new place?
Two measures, because they fail differently:
  - layout: ORB keypoints matched between the two pictures and fitted to one homography. Many inliers mean the
    same walls and windows in the same arrangement, i.e. the same place.
  - look: cosine similarity of DINOv2 image embeddings. High for a copy, but also fairly high for a different
    street in the same mood, so it is reported and not used alone.
usage: copy_check.py <seed> <candidate> [<candidate> ...]   (prints one JSON line per candidate)"""
import json, sys
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

INLIER_COPY = 60       # homography inliers at or above this: a copy
INLIER_SUSPECT = 25    # between the two: look at it

def gray(path, side=1024):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    s = side / max(g.shape)
    g = cv2.resize(g, (round(g.shape[1] * s), round(g.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(g)  # dusk pictures are low contrast

def layout(a, b):
    orb = cv2.ORB_create(4000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return 0, 0
    good = [m for m, n in (p for p in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return len(good), 0
    src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    return len(good), int(mask.sum()) if mask is not None else 0

dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
dino = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()

def embed(path):
    with torch.no_grad():
        o = dino(**proc(images=Image.open(path).convert("RGB"), return_tensors="pt").to(dev))
    return torch.nn.functional.normalize(o.pooler_output[0], dim=0)

seed, cands = sys.argv[1], sys.argv[2:]
gs, es = gray(seed), embed(seed)
for c in cands:
    matches, inliers = layout(gs, gray(c))
    look = float(es @ embed(c))
    verdict = "copy" if inliers >= INLIER_COPY else "suspect" if inliers >= INLIER_SUSPECT else "new place"
    print(json.dumps({"candidate": c.split("/")[-1], "orb_matches": matches, "homography_inliers": inliers, "dino_cosine": round(look, 3), "verdict": verdict}))
